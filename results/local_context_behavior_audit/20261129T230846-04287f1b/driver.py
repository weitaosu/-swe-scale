import json,re,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run,versions
from swe_study.common import write_json,sha256_file
from swe_study.data import text_content

server=ROOT/'results/local_trained_adapter_server/20261129T225511-23c36e3a'
state=ROOT/'results/benchmark_local_15b_context_v2'
with Run('local_context_behavior_audit',{'server_run':str(server.relative_to(ROOT)),
         'scope':'Real final 1.5B adapter, one paired pvlib-807 diagnostic'}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen2.5-Coder-1.5B-Instruct',local_files_only=True)
    tasks={row['instance_id']:row['problem_statement'] for row in
           (json.loads(line) for line in (state/'development/task_budgets.jsonl').read_text().splitlines())}
    pending={};stats={};retention=[];errors=[]
    for line in (server/'events.jsonl').read_text().splitlines():
        event=json.loads(line)
        if event['event']=='context_window':pending[event['request_id']]=event
        elif event['event'] in ('context_rejected','tool_parse_error'):errors.append(event)
        elif event['event']=='completion':
            condition=event['condition'];window=pending.pop(event['request_id'])
            assert window['policy']=='history-window-v2' and window['prompt_tokens']<=window['input_limit']
            messages=[{**m,'content':text_content(m.get('content'))} for m in event['request']['messages']]
            effective=window.get('effective_messages')
            if effective is None:effective=messages
            issue=' '.join(tasks[event['task_id']].split())
            anchor=next(i for i,m in enumerate(messages) if m['role']=='user' and issue in ' '.join(m['content'].split()))
            groups=[]
            for message in messages[anchor+1:]:
                if message['role']=='assistant' or not groups:groups.append([])
                groups[-1].append(message)
            compact=[m for group in groups[-2:] for m in group if m['role'] in ('user','tool') and m['content']
                     and len(tok.encode(m['content'],add_special_tokens=False))<=256]
            if window.get('retained_exchange_count',len(groups))>=2:
                assert all(m in effective for m in compact)
            retention.append({'request_id':event['request_id'],'condition':condition,
                              'input_tokens':window['prompt_tokens'],'input_limit':window['input_limit'],
                              'recent_compact_results':len(compact),'compact_results_preserved':sum(m in effective for m in compact),
                              'window_changed':window['changed']})
            item=stats.setdefault(condition,{'requests':0,'completion_tokens':0,'windowed_requests':0,
                                             'tool_functions':Counter(),'editor_commands':Counter(),'first_actions':[]})
            item['requests']+=1;item['completion_tokens']+=event['response']['usage']['completion_tokens']
            item['windowed_requests']+=window['changed']
            raw=event['raw_output'];functions=re.findall(r'<function=([^>]+)>',raw)
            item['tool_functions'].update(functions)
            if 'str_replace_editor' in functions:item['editor_commands'].update(re.findall(r'<parameter=command>(.*?)</parameter>',raw,re.S))
            if len(item['first_actions'])<3:item['first_actions'].append(raw)
    assert not errors
    for condition,item in stats.items():
        episode=json.loads((state/'development/tasks/pvlib__pvlib-python-807'/(condition+'.json')).read_text())
        item.update(status=episode['status'],resolved=episode.get('resolved'),agent_error=episode.get('agent_error'),
                    patch_characters=len(episode['prediction']['model_patch']))
        outputs=list((ROOT/episode['agent_run']/'openhands').rglob('output.jsonl'))
        assert len(outputs)==1
        history=json.loads(outputs[0].read_text().splitlines()[0])['history']
        item['tool_observation_errors']=[{'observation':e.get('observation'),'content':str(e.get('content',''))[:1200]}
                                         for e in history if e.get('observation')=='error' or
                                         str(e.get('content','')).lstrip().startswith('ERROR:')]
    report={'context_retention_passed':True,'api_errors':errors,'episodes':stats,'request_audits':retention,
            'adapter_sha256':sha256_file(ROOT/'checkpoints/cloud/qwen-1.5b-32k-61871419/adapter_model.safetensors'),
            'base_revision':'2e1fd397ee46e1388853d2af2c993145b0f1098a',
            'reference_gold_control':'results/benchmark_gold_control/20261129T225118-02fd0692/grade_validation.json',
            'scope':'One real-model paired pvlib-807 diagnostic; not a complete development benchmark',
            'limitation':'Context correctness does not imply issue-solving ability; no assertion of equivalent CUDA outputs across hosts'}
    write_json(run.path/'validation.json',report)
    print(json.dumps({k:{n:v for n,v in item.items() if n!='first_actions'} for k,item in stats.items()},indent=2))
