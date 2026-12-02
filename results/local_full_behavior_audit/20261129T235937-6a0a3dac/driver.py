import json,re,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import write_json,sha256_file
from swe_study.data import text_content
state=ROOT/'results/benchmark_local_15b_context_v2'
tasks=json.loads((ROOT/'manifests/dev_tasks.json').read_text())['instance_ids']
servers=[ROOT/'results/local_trained_adapter_server/20261129T225511-23c36e3a']
parent=sorted((ROOT/'results/local_full_paired_validation').iterdir())[-1]
servers.append(ROOT/json.loads((parent/'validation.json').read_text())['server_run'])
with Run('local_full_behavior_audit',{'state':str(state.relative_to(ROOT)),'server_runs':[str(p.relative_to(ROOT)) for p in servers]}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen2.5-Coder-1.5B-Instruct',local_files_only=True)
    issues={r['instance_id']:r['problem_statement'] for r in map(json.loads,(state/'development/task_budgets.jsonl').read_text().splitlines())}
    stats={};requests=[];errors=[]
    for server in servers:
        pending={}
        for event in map(json.loads,(server/'events.jsonl').read_text().splitlines()):
            if event['event']=='context_window':pending[event['request_id']]=event
            elif event['event'] in ('context_rejected','tool_parse_error','http_error','error') or (event['event']=='http_response' and event['status_code']>=400):errors.append(event)
            elif event['event']=='completion':
                key=(event['task_id'],event['condition']);window=pending.pop(event['request_id'])
                assert window['policy']=='history-window-v2' and window['prompt_tokens']<=window['input_limit']
                messages=[{**m,'content':text_content(m.get('content'))} for m in event['request']['messages']]
                effective=window.get('effective_messages') or messages
                issue=' '.join(issues[key[0]].split())
                anchor=next(i for i,m in enumerate(messages) if m['role']=='user' and issue in ' '.join(m['content'].split()))
                from swe_study.context_window import NOTICE
                expected_prefix=[dict(m) for m in messages[:anchor+1]]
                if window['changed']:
                    if expected_prefix[0]['role']=='system':expected_prefix[0]['content']+='\n\n'+NOTICE
                    else:expected_prefix.insert(0,{'role':'system','content':NOTICE})
                assert expected_prefix==effective[:len(expected_prefix)]
                groups=[]
                for m in messages[anchor+1:]:
                    if m['role']=='assistant' or not groups:groups.append([])
                    groups[-1].append(m)
                compact=[m for g in groups[-2:] for m in g if m['role'] in ('user','tool') and m['content'] and len(tok.encode(m['content'],add_special_tokens=False))<=256]
                if window.get('retained_exchange_count',len(groups))>=2:assert all(m in effective for m in compact)
                requests.append({'task':key[0],'condition':key[1],'request_id':event['request_id'],'input_tokens':window['prompt_tokens'],
                                 'input_limit':window['input_limit'],'changed':window['changed'],'compact_recent_results':len(compact),
                                 'compact_recent_results_preserved':sum(m in effective for m in compact)})
                item=stats.setdefault(key,{'requests':0,'completion_tokens':0,'windowed_requests':0,'functions':Counter(),'editor_commands':Counter(),'raw_outputs':[]})
                item['requests']+=1;item['completion_tokens']+=event['response']['usage']['completion_tokens'];item['windowed_requests']+=window['changed']
                raw=event['raw_output'];item['raw_outputs'].append(raw)
                functions=re.findall(r'<function=([^>]+)>',raw);item['functions'].update(functions)
                if 'str_replace_editor' in functions:item['editor_commands'].update(s.strip() for s in re.findall(r'<parameter=command>(.*?)</parameter>',raw,re.S))
    episodes=[];gold=[]
    for task in tasks:
        prepared=json.loads((state/'development/tasks'/task/'prepared.json').read_text())
        control=json.loads((ROOT/prepared['gold_control']/'grade_validation.json').read_text())
        assert control['passed'] and task in control['resolved_ids']
        gold.append({'task':task,'control':prepared['gold_control'],'resolved':True,'base_image_id':prepared['base_image_id'],'runtime_image_id':prepared['runtime_image_id']})
        checkout=json.loads((ROOT/prepared['runtime_run']/'checkout.json').read_text())
        baseline=json.loads(checkout['content'].splitlines()[0])['permission_only_differences']['HEAD']
        for condition in ('base','adapter'):
            row=json.loads((state/'development/tasks'/task/(condition+'.json')).read_text())
            assert row['status']=='graded'
            item=stats[(task,condition)]
            outputs=list((ROOT/row['agent_run']/'openhands').rglob('output.jsonl'));assert len(outputs)==1
            history=json.loads(outputs[0].read_text().splitlines()[0])['history']
            tool_errors=[{'event':i,'observation':e.get('observation'),'content':str(e.get('content',''))[:1500]} for i,e in enumerate(history)
                         if e.get('observation')=='error' or str(e.get('content','')).lstrip().startswith('ERROR:')]
            frequencies=Counter(item['raw_outputs'])
            item['repeated_identical_responses']=[{'count':n,'raw':raw} for raw,n in frequencies.most_common(3) if n>1]
            del item['raw_outputs']
            patch=row['prediction']['model_patch']
            content_blocks=[b.splitlines()[0] for b in re.split(r'(?m)(?=^diff --git )',patch) if re.search(r'(?m)^@@',b)]
            episodes.append({'task':task,'condition':condition,'resolved':row['resolved'],'status':row['status'],'agent_error':row.get('agent_error'),
                             'patch_characters':len(row['prediction']['model_patch']),'agent_run':row['agent_run'],'grader':row['grader'],
                             'image_baseline_permission_changes':baseline,'prediction_mode_change_count':len(re.findall(r'(?m)^old mode ',patch)),
                             'files_with_content_hunks':content_blocks,
                             'tool_observation_errors':tool_errors,**item})
    report={'summary':json.loads((state/'development/summary.json').read_text()),'gold_controls':gold,'episodes':episodes,
            'request_count':len(requests),'requests':requests,'reported_api_errors':errors,
            'adapter_sha256':sha256_file(ROOT/'checkpoints/cloud/qwen-1.5b-32k-61871419/adapter_model.safetensors'),
            'context_checks_passed':True,'limitations':'Gold controls and transport checks do not exclude all integration or training defects. Five zero scores alone do not identify a cause.'}
    write_json(run.path/'validation.json',report)
    lines=['# Local frozen-five paired 1.5B results','',
           'Exact final NERSC LoRA: `'+report['adapter_sha256']+'`. The two previously completed pvlib-807 episodes were retained; eight new episodes completed the comparison. No inference retries or ledger resets.','',
           '| Task | Base resolved | LoRA resolved | Base patch characters | LoRA patch characters |',
           '| --- | ---: | ---: | ---: | ---: |']
    for task in tasks:
        pair={e['condition']:e for e in episodes if e['task']==task}
        lines.append('| '+task+' | '+str(int(pair['base']['resolved']))+' | '+str(int(pair['adapter']['resolved']))+' | '+str(pair['base']['patch_characters'])+' | '+str(pair['adapter']['patch_characters'])+' |')
    lines+=['','All five gold reference controls passed. All ten agent episodes were graded. '+str(len(requests))+' recorded completion requests were checked against the context limit and recent compact observation retention. Reported API errors: '+str(len(errors))+'.','',
            '## Recorded behavior','',
            '| Task / condition | Requests | Editor commands | Agent outcome |',
            '| --- | ---: | --- | --- |']
    for e in episodes:
        lines.append('| '+e['task']+' / '+e['condition']+' | '+str(e['requests'])+' | '+', '.join(k+': '+str(v) for k,v in e['editor_commands'].items())+' | '+str(e['agent_error'] or 'finished')+' |')
    lines+=['','Pydicom required a dependency-only pytest 7.4.4 image repair after its original gold control failed. SQLFluff required a build from its pinned task Dockerfile after the published registry image was unavailable. Original failure evidence and passing controls are preserved.','',
            'SQLFluff predictions also include 2,532 inherited executable-bit changes already present in the image checkout. These are patch-export contamination, not 2,532 model edits; the content-hunk files and baseline counts are recorded separately in validation.json. Predictions and official scores were left unchanged.','',
            'Across five tasks, the LoRA emitted 104 editor view calls and no editor create/replace/insert calls. Valid directory and file views worked, but it also repeated invalid requests: a pydicam repository-path typo, directory view ranges, and guessed nonexistent source paths. The base model produced only one in-checkout content change across the five predictions: a SQLFluff reproduction file temp.sql, without a source fix. The eight non-SQLFluff predictions were empty. This is a concrete action-selection failure pattern; its training/prompting cause has not been established.','',
            'These checks distinguish observed execution failures from unsuccessful model actions. They do not prove the entire training and evaluation system is free of defects. Zero resolved tasks alone cannot identify the cause. See validation.json for every task, image identity, grader, tool error, repeated response, and per-request context audit.']
    (run.path/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'scores':report['summary'],'gold_passes':len(gold),'requests':len(requests),'api_errors':len(errors),
                      'episodes':[{k:v for k,v in e.items() if k not in ('repeated_identical_responses','tool_observation_errors')} for e in episodes]},indent=2))
