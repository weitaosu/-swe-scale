from copy import deepcopy
import json
import pytest
from swe_study.context_window import fit_history,NOTICE,CLIP


class ExactTokenizer:
    def encode(self,text,**kwargs):return list(text.encode('utf-8'))
    def decode(self,ids,**kwargs):return bytes(ids).decode('utf-8',errors='replace')
    def apply_chat_template(self,rows,tools=None,**kwargs):
        return json.dumps({'messages':rows,'tools':tools},ensure_ascii=False)


def token_count(rows,tools=None):
    tok=ExactTokenizer()
    return len(tok.encode(tok.apply_chat_template(rows,tools=tools)))


def test_under_budget_preserves_complete_prompt_and_input_objects():
    rows=[{'role':'system','content':'instructions'},{'role':'user','content':'Fix widget'}]
    copied=deepcopy(rows);out,audit=fit_history(rows,None,ExactTokenizer(),1000,'Fix widget')
    assert out==rows==copied and not audit['changed']
    assert audit['prompt_tokens']==token_count(rows)


def test_window_discards_whole_old_tool_exchanges_but_keeps_issue_and_recent_pair():
    rows=[{'role':'system','content':'instructions'},{'role':'user','content':'Fix widget'}]
    for i in range(3):
        rows.extend([{'role':'assistant','content':'inspect','tool_calls':[{'id':str(i),'function':{'name':'read'}}]},
                     {'role':'tool','tool_call_id':str(i),'content':('old output '*80 if i<2 else 'latest result')}])
    copied=deepcopy(rows);out,audit=fit_history(rows,[{'name':'read'}],ExactTokenizer(),700,'Fix widget',policy='history-window-v1')
    assert rows==copied and out[1]==rows[1]
    assert out[-2:]==rows[-2:] and NOTICE in out[0]['content']
    assert audit['dropped_message_indices']==[2,3,4,5]
    assert not audit['clipped_messages'] and token_count(out,[{'name':'read'}])<=700


def test_oversized_latest_observation_is_marked_and_logged_without_editing_action():
    rows=[{'role':'system','content':'instructions'},{'role':'user','content':'Fix widget'},
          {'role':'assistant','content':'read large file','tool_calls':[{'id':'latest'}]},
          {'role':'tool','tool_call_id':'latest','content':'BEGIN '+('x'*4000)+' END'}]
    copied=deepcopy(rows);out,audit=fit_history(rows,None,ExactTokenizer(),650,'Fix widget')
    assert rows==copied and out[1:3]==rows[1:3]
    assert out[-1]['tool_call_id']=='latest' and CLIP in out[-1]['content']
    assert out[-1]['content'].startswith('BEGIN') and out[-1]['content'].endswith('END')
    assert audit['clipped_messages'][0]['message_index']==3 and token_count(out)<=650
    assert audit['original_prompt_tokens']>audit['prompt_tokens']
    assert token_count(out)>=640


@pytest.mark.parametrize('issue,rows',[
    ('Fix widget',[{'role':'user','content':'unrelated '+'x'*1000}]),
    ('Fix widget',[{'role':'system','content':'x'*1000},{'role':'user','content':'Fix widget'}]),
    ('Fix widget',[{'role':'user','content':'Fix widget'},{'role':'assistant','content':'x'*1000}])])
def test_protected_issue_or_action_is_never_silently_clipped(issue,rows):
    original=deepcopy(rows)
    with pytest.raises(ValueError):fit_history(rows,None,ExactTokenizer(),500,issue)
    assert rows==original


@pytest.mark.parametrize('observation_role',['user','tool'])
def test_large_reread_preserves_previous_grep_result_and_complete_actions(observation_role):
    rows=[{'role':'system','content':'instructions'},{'role':'user','content':'Fix widget'}]
    for i,output in enumerate(('old directory '*400,'759:def dcmread(fp):','BEGIN '+('source '*4000)+' END')):
        rows.extend([{'role':'assistant','content':f'command {i}','tool_calls':[{'id':str(i)}]},
                     {'role':observation_role,'content':output,**({'tool_call_id':str(i)} if observation_role=='tool' else {})}])
    original=deepcopy(rows)
    out,audit=fit_history(rows,None,ExactTokenizer(),1700,'Fix widget')
    assert rows==original and out[1]==rows[1]
    assert out[-4]==rows[-4] and out[-3]==rows[-3] and out[-2]==rows[-2]
    assert out[-1]['content'].startswith('BEGIN') and out[-1]['content'].endswith('END')
    assert CLIP in out[-1]['content'] and token_count(out)<=1700
    assert audit['policy']=='history-window-v2' and audit['retained_exchange_count']==2
    assert audit['dropped_message_indices']==[2,3]
    assert [item['message_index'] for item in audit['clipped_messages']]==[7]
    legacy,_=fit_history(rows,None,ExactTokenizer(),1700,'Fix widget',policy='history-window-v1')
    assert not any('759:def dcmread' in message.get('content','') for message in legacy)


def test_repeated_full_file_reads_keep_previous_location_each_time():
    rows=[{'role':'system','content':'instructions'},{'role':'user','content':'Fix widget'}]
    snapshots=[]
    for iteration in range(3):
        rows.extend([{'role':'assistant','content':'grep location'},
                     {'role':'user','content':'759:def dcmread(fp):'},
                     {'role':'assistant','content':'read full file'},
                     {'role':'user','content':'file head '+('code '*3000)+' file tail'}])
        before=deepcopy(rows)
        out,audit=fit_history(rows,None,ExactTokenizer(),1500,'Fix widget')
        assert rows==before and token_count(out)<=1500
        assert out[-4]==rows[-4] and out[-3]==rows[-3] and out[-2]==rows[-2]
        snapshots.append(audit)
    assert all(item['retained_exchange_count']>=2 for item in snapshots)


def test_large_observations_are_bounded_before_evicting_compact_findings():
    rows=[{'role':'system','content':'instructions'},{'role':'user','content':'Fix widget'},
          {'role':'assistant','content':'grep location'},{'role':'user','content':'759:def dcmread(fp):'},
          {'role':'assistant','content':'read file'},{'role':'user','content':'x'*10000}]
    out,audit=fit_history(rows,None,ExactTokenizer(),2000,'Fix widget')
    assert out[-4:-1]==rows[-4:-1] and not audit['dropped_message_indices']
    assert audit['clipped_messages'] and token_count(out)<=2000


def test_actions_too_large_for_two_groups_fall_back_to_one_complete_exchange():
    rows=[{'role':'system','content':'instructions'},{'role':'user','content':'Fix widget'},
          {'role':'assistant','content':'a'*1500},{'role':'user','content':'old result'},
          {'role':'assistant','content':'latest action'},{'role':'user','content':'latest result'}]
    out,audit=fit_history(rows,None,ExactTokenizer(),700,'Fix widget')
    assert out[-2:]==rows[-2:] and audit['dropped_message_indices']==[2,3]
    assert audit['retained_exchange_count']==1 and token_count(out)<=700


def test_unknown_policy_is_rejected_even_when_prompt_fits():
    with pytest.raises(ValueError,match='Unknown history window policy'):
        fit_history([],None,ExactTokenizer(),1000,'Fix widget',policy='unknown')
