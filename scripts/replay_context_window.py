#!/usr/bin/env python3
"""Compare saved server windows with v2 using tokenization only; no inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import local_path,read_json,read_jsonl,setup_environment,write_json
from swe_study.context_window import fit_history,POLICY
from swe_study.data import text_content


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-run',required=True)
    args=parser.parse_args();setup_environment()
    folder=local_path(args.server_run);config=read_json(folder/'run.json')['config']
    task_file=config.get('task_budget_file')
    if not task_file:raise ValueError('Select a server run with a frozen task-budget file')
    tasks={row['instance_id']:row['problem_statement'] for _,row in read_jsonl(task_file)}
    with Run('context_window_replay',vars(args)) as run:
        from transformers import AutoTokenizer
        model='models/Qwen2.5-Coder-'+config['size']+'-Instruct'
        tokenizer=AutoTokenizer.from_pretrained(local_path(model),local_files_only=True)
        pending={};results=[];counts=Counter();digest=hashlib.sha256();partial=0
        with (folder/'events.jsonl').open('rb') as stream:
            for raw in stream:
                digest.update(raw)
                try:event=json.loads(raw)
                except json.JSONDecodeError:
                    if raw.endswith(b'\n'):raise
                    partial+=1;continue
                request_id=event.get('request_id')
                if event.get('event')=='context_window':
                    pending[request_id]=event
                    continue
                if event.get('event')!='completion':continue
                old=pending.pop(request_id,None)
                if old is None:raise ValueError('Missing recorded window for '+str(request_id))
                task=event['task_id'];request=event['request']
                messages=[{**m,'content':text_content(m.get('content'))} for m in request['messages']]
                effective,audit=fit_history(messages,request.get('tools') or None,tokenizer,
                                            old['input_limit'],tasks[task],policy=POLICY)
                # Check all compact observations in the newest two exchanges,
                # using the same grouping boundary as the window implementation.
                anchor=next(i for i,m in enumerate(messages) if m['role']=='user' and
                            ' '.join(tasks[task].split()) in ' '.join(m['content'].split()))
                groups=[]
                for m in messages[anchor+1:]:
                    if m['role']=='assistant' or not groups:groups.append([])
                    groups[-1].append(m)
                compact=[m for group in groups[-2:] for m in group if m['role'] in ('user','tool')
                         and m['content'] and len(tokenizer.encode(m['content'],add_special_tokens=False))<=256]
                kept=sum(m in effective for m in compact)
                if audit.get('retained_exchange_count',len(groups))>=2 and kept!=len(compact):
                    raise AssertionError('Compact recent observation was not preserved')
                old_messages=old.get('effective_messages')
                if old_messages is None:old_messages=messages
                old_kept=sum(m in old_messages for m in compact)
                row={'request_id':request_id,'task':task,'condition':event['condition'],
                     'original_prompt_tokens':audit['original_prompt_tokens'],
                     'old_prompt_tokens':old['prompt_tokens'],'new_prompt_tokens':audit['prompt_tokens'],
                     'old_dropped_messages':len(old['dropped_message_indices']),
                     'new_dropped_messages':len(audit['dropped_message_indices']),
                     'recent_compact_observations':len(compact),'old_compact_kept':old_kept,'new_compact_kept':kept,
                     'retained_exchanges':audit.get('retained_exchange_count',len(groups)),
                     'clipped_messages':audit['clipped_messages']}
                results.append(row);counts['requests']+=1
                counts['improved_recent_observation_retention']+=kept>old_kept
                counts['reduced_recent_observation_retention']+=kept<old_kept
                print(task,event['condition'],'input',old['prompt_tokens'],'->',audit['prompt_tokens'],
                      'recent compact results kept',str(old_kept)+' -> '+str(kept)+'/'+str(len(compact)))
        if not results:raise ValueError('No completed windowed requests found')
        report={'passed':True,'policy':POLICY,'server_run':str(folder.relative_to(ROOT)),
                'events_read_sha256':digest.hexdigest(),'partial_final_lines_skipped':partial,
                'summary':dict(counts),'requests':results,
                'scope':'Saved requests with real local tokenizer; no inference, scores, predictions or token ledgers changed',
                'limitation':'Offline retention check; later model actions would differ under the new policy'}
        write_json(run.path/'validation.json',report)
        print(json.dumps(report['summary'],indent=2))


if __name__=='__main__':main()
