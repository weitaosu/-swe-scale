import json,re,sys,random,difflib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import write_json,sha256_file
from swe_study.tokenization import encode_assistant_only,template_tools
from swe_study.data import text_content

with Run('zero_score_training_audit',{'scope':'Reconstruct exact selected training targets and compare real inference prompt formats'}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen2.5-Coder-1.5B-Instruct',local_files_only=True)
    exp=json.loads((ROOT/'checkpoints/cloud/qwen-1.5b-32k-61871419/experiment.json').read_text())
    source=ROOT/exp['config']['train_file'];assert sha256_file(source)==exp['train_source_sha256']
    rows=[json.loads(l) for l in source.read_text().splitlines()];random.Random(exp['config']['seed']).shuffle(rows)
    totals=Counter();commands=Counter();first=Counter();lengths=[];excluded=[];selections=[];prompts=Counter();fixtures=[]
    for row in rows:
        try: encoded=encode_assistant_only(tok,row,exp['config']['max_length'])
        except ValueError as exc:excluded.append({'task':row['instance_id'],'reason':str(exc)});continue
        decoded=tok.decode([i for i in encoded['labels'] if i!=-100],skip_special_tokens=False)
        totals['examples']+=1;totals['processed_tokens']+=len(encoded['input_ids']);totals['target_tokens']+=encoded['target_tokens']
        lengths.append(len(encoded['input_ids']))
        commands.update(x.strip() for x in re.findall(r'<parameter=command>(.*?)</parameter>',decoded,re.S) if len(x)<50)
        messages=row['messages'];system=next(m['content'] for m in messages if m['role']=='system');prompts[system]+=1
        actions=[m['content'] for m in messages if m['role']=='assistant']
        first.update(re.findall(r'<parameter=command>(.*?)</parameter>',actions[0],re.S)[:1])
        selections.append({'task':row['instance_id'],'tokens':len(encoded['input_ids']),'targets':encoded['target_tokens'],'mode':row['tool_prompt_mode']})
        # Two first edit transitions short enough for local teacher-forcing/generation.
        for i,m in enumerate(messages):
            if m['role']!='assistant' or not re.search(r'<parameter=command>\s*(str_replace|create|insert)\s*</parameter>',m['content']):continue
            if len(fixtures)>=6:break
            prefix=tok.apply_chat_template(messages[:i],tools=template_tools(row),tokenize=False,add_generation_prompt=True)
            if len(tok.encode(prefix,add_special_tokens=False))<=5600 and len(tok.encode(m['content'],add_special_tokens=False))<=600:
                fixtures.append({'task':row['instance_id'],'row_id':row['trajectory_id'],'assistant_index':i,'messages':messages[:i],
                                 'tools':template_tools(row),'target':m['content'],'prompt_tokens':len(tok.encode(prefix,add_special_tokens=False))})
        if totals['examples']%100==0:print('Encoded',totals['examples'],flush=True)
    episodes=json.loads((ROOT/'results/local_full_behavior_audit/20261129T235937-6a0a3dac/validation.json').read_text())['episodes']
    server=ROOT/'results/local_trained_adapter_server/20261129T233905-dcc276ee'
    inference=next(e for e in map(json.loads,(server/'events.jsonl').read_text().splitlines()) if e['event']=='completion' and e['condition']=='adapter')
    runtime_messages=[{**m,'content':text_content(m.get('content'))} for m in inference['request']['messages']]
    inference_system=runtime_messages[0]['content'];common_system=prompts.most_common(1)[0][0]
    (run.path/'training_system.txt').write_text(common_system)
    (run.path/'inference_system.txt').write_text(inference_system)
    (run.path/'system.diff').write_text('\n'.join(difflib.unified_diff(common_system.splitlines(),inference_system.splitlines(),fromfile='training',tofile='inference')))
    write_json(run.path/'edit_fixtures.json',fixtures)
    report={'source_sha256':sha256_file(source),'totals':dict(totals),'selected':selections,'excluded':excluded,
            'labeled_commands':dict(commands),'first_commands':dict(first),'unique_training_systems':len(prompts),
            'training_systems':[{'count':n,'characters':len(s),'token_count':len(tok.encode(s,add_special_tokens=False))} for s,n in prompts.most_common()],
            'inference_system_tokens':len(tok.encode(inference_system,add_special_tokens=False)),
            'inference_system_matches_training':inference_system in prompts,
            'recorded_processed_tokens':exp['token_counts']['processed'],'recorded_target_tokens':exp['token_counts']['targets'],
            'three_epoch_processed_matches':totals['processed_tokens']*3==exp['token_counts']['processed'],
            'three_epoch_targets_match':totals['target_tokens']*3==exp['token_counts']['targets'],
            'local_edit_fixtures':len(fixtures)}
    write_json(run.path/'validation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('selected','excluded','training_systems')},indent=2))
