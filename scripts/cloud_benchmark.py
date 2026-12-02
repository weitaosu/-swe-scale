#!/usr/bin/env python3
"""Stage CPU preparation, paired GPU-backed agent inference and official CPU grading."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import local_path,read_json,read_jsonl,setup_environment,write_json,write_jsonl
from swe_study.benchmark import initialize_study,record_path,study_summary,grade_one,verify_worker_mapping
from swe_study.agent_protocol import agent_config_toml
from swe_study.evaluation import public_instance,merge_grading_metadata,export_predictions,load_grading_task
from swe_study.storage import StorageGuard
from swe_study.container_options import pull_reference
from swe_study.container_images import persist_images


@contextmanager
def study_lock(state):
    folder=ROOT/'.cache/benchmark_locks';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(hashlib.sha256(str(local_path(state)).encode()).hexdigest()+'.lock')
    with path.open('a') as handle:
        try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another process owns this benchmark study') from None
        yield


def child_path(record,stage):
    prefix='Run log: '+str(ROOT/'results'/stage)+'/'
    paths=[Path(line[len('Run log: '):]) for line in Path(record['stdout_path']).read_text().splitlines() if line.startswith(prefix)]
    if len(paths)!=1: raise ValueError('Expected one audited '+stage+' child run')
    return local_path(paths[0])


def containers_for_run(run_id):
    import docker
    client=docker.from_env(timeout=60)
    try:
        for container in client.containers.list(all=True,filters={'label':'cs6158.condition_id='+run_id}):
            if not container.name.startswith(('openhands-runtime-cs6158-','sweb.eval.')):
                raise ValueError('Unexpected labelled container preserved')
            container.remove(force=True)
    finally: client.close()


def prepare(run,row,state,suite):
    from swe_study.docker_storage import require_storage
    require_storage();guard=StorageGuard()
    import docker
    client=docker.from_env(timeout=120)
    try:
        key=row['instance_id'];path=record_path(state,suite,key)
        previous=read_json(path) if path.exists() else None
        mapping=read_json('manifests/image_overrides.json')['overrides'].get(key) if previous else None
        if previous and (not mapping or (previous['base_image_id']==mapping['image_id'] and
                                         mapping.get('status')=='gold_and_blank_controls_passed')):
            try:
                for image_id in [previous['base_image_id'],previous['runtime_image_id']]: client.images.get(image_id)
                persist_images(run,client,[previous['base_image_id'],previous['runtime_image_id']],guard)
                print('Already prepared:',key);return
            except docker.errors.ImageNotFound: pass
        for condition in ('base','adapter'):
            attempt=record_path(state,suite,key,condition)
            if attempt.exists():
                raise ValueError('A task with recorded predictions lost its prepared images; preserve/restore the exact image IDs before continuing')
        if previous:
            write_json(run.path/'previous_preparation.json',previous)
        task=load_grading_task(key)
        merge_grading_metadata(row,task)
        overrides=ROOT/'manifests/image_overrides.json'
        if not overrides.exists(): write_json(overrides,{'overrides':{}})
        repair=read_json(overrides)['overrides'].get(key,{})
        if repair and repair.get('status')!='gold_and_blank_controls_passed':
            raise ValueError('Candidate image repair requires passing controls before reuse')
        image=repair.get('image',task['image'])
        before={item.id for item in client.images.list(all=True)}
        write_json(run.path/'preparation_images_before.json',{'instance_id':key,'image_ids':sorted(before)})
        try: base=client.images.get(image)
        except docker.errors.ImageNotFound:
            guard.check(15*10**9)
            run.command(['docker','pull',pull_reference(image)],guard=guard,timeout=1800)
            base=client.images.get(image)
        gold={'instance_id':key,'model_name_or_path':'gold-control','model_patch':row['patch']}
        with Run('benchmark_gold_control',{'instance_id':key,'suite':suite}) as gold_run:
            try: control=grade_one(gold_run,row,gold,'gold')
            finally: containers_for_run(gold_run.id)
        with Run('benchmark_blank_control',{'instance_id':key,'suite':suite}) as blank_run:
            blank={**gold,'model_name_or_path':'blank-control','model_patch':''}
            try: grade_one(blank_run,row,blank,'blank')
            finally: containers_for_run(blank_run.id)
        cache_path=ROOT/'manifests/runtime_cache.json'
        cache=read_json(cache_path) if cache_path.exists() else {}
        # Cache entries are node/engine dependent; an absent image is rebuilt
        # before any predictions and never silently substituted mid-condition.
        cache.pop(key,None);write_json(cache_path,cache)
        public=run.path/'public_task.json';write_json(public,[public_instance(row)])
        # Preparation creates its own inner run ID. Its close is explicitly
        # scoped in prepare_task_runtime.py; no global exit hook is needed.
        result=run.command([ROOT/'.envs/agent/bin/python',ROOT/'scripts/prepare_task_runtime.py',
                            '--task-file',public],guard=guard,timeout=3600)
        runtime_run=child_path(result,'benchmark_runtime_prepare')
        runtime=read_json(runtime_run/'runtime.json')
        persist_images(run,client,[base.id,runtime['runtime_image_id']],guard)
        cache[key]={k:runtime[k] for k in ('base_image','runtime_image','runtime_image_id')}
        write_json(cache_path,cache)
        after={item.id for item in client.images.list(all=True)}
        item={**runtime,'base_image_id':base.id,'base_repo_digests':base.attrs.get('RepoDigests'),
              'gold_control':str(gold_run.path.relative_to(ROOT)),'gold_passed':control['passed'],
              'blank_control':str(blank_run.path.relative_to(ROOT)),
              'new_image_ids':sorted(after-before),'runtime_run':str(runtime_run.relative_to(ROOT))}
        write_json(path,item)
        print('Prepared:',key)
    finally: client.close()


def verify_prepared_images(client,entry,key,*,runtime):
    from swe_study.runtime import require_image_identity
    if entry['instance_id']!=key or not entry.get('passed') or not entry.get('gold_passed'):
        raise ValueError('Expected a passing preparation for '+key)
    repair=read_json('manifests/image_overrides.json')['overrides'].get(key,{})
    base=repair.get('image') or load_grading_task(key)['image']
    if base!=entry['base_image']:
        raise ValueError('Active base image mapping differs from the prepared task: '+key)
    require_image_identity(client.images.get(base).id,entry['base_image_id'],'Prepared base image tag changed')
    if not runtime:
        return
    cache=read_json('manifests/runtime_cache.json').get(key,{})
    runtime_name=repair.get('runtime_image') or cache.get('runtime_image')
    if runtime_name!=entry['runtime_image'] or (not repair.get('runtime_image') and cache.get('base_image')!=base):
        raise ValueError('Active runtime mapping differs from the prepared task: '+key)
    require_image_identity(client.images.get(runtime_name).id,entry['runtime_image_id'],'Prepared runtime image tag changed')


def predict(run,row,state,suite,identity,base_url):
    key=row['instance_id'];prepared=record_path(state,suite,key)
    if not prepared.exists(): raise ValueError('Prepare this task on CPU before requesting GPU inference: '+key)
    if suite=='development20':
        from partial_report import matching_calibration
        calibration=matching_calibration(read_json(prepared))
        if calibration is None:
            raise ValueError('Run partial_report.py calibrate on this exact preparation before predicting')
        run.event('development20_calibration',instance_id=key,calibration=str(calibration.relative_to(ROOT)))
    import docker
    client=docker.from_env(timeout=60)
    try:
        entry=read_json(prepared)
        verify_prepared_images(client,entry,key,runtime=True)
    finally: client.close()
    with urllib.request.urlopen(base_url.removesuffix('/v1')+'/health',timeout=30) as response:
        health=json.load(response)
    cfg=identity['agent_config']
    import re
    from swe_study.common import canonical_hash
    tasks={entry['instance_id']:re.sub(r'\s+',' ',entry['problem_statement']).strip()
           for _,entry in read_jsonl(local_path(state)/suite/'task_budgets.jsonl')}
    expected_model='cs6158-'+Path(identity['model']).name
    if (health.get('model')!=expected_model or not health.get('paired') or health.get('adapter_weights_sha256')!=identity['adapter_weights_sha256']
            or health.get('quantization')!='nf4' or health.get('task_set_sha256')!=canonical_hash(tasks)
            or health['max_context']!=cfg['max_context_tokens']
            or health.get('task_token_budget')!=cfg['max_generated_tokens_per_task']
            or health.get('context_policy','reject')!=cfg.get('context_policy','reject')
            or health.get('max_new_tokens')!=cfg['max_new_tokens']):
        raise ValueError('Paired model server does not match the frozen study protocol')
    import time
    deadline=health.get('allocation_deadline_unix')
    remaining_conditions=sum(not record_path(state,suite,key,condition).exists() for condition in ('base','adapter'))
    if deadline and deadline-time.time()<remaining_conditions*cfg['task_timeout_seconds']+300:
        raise ValueError('GPU allocation has insufficient time for the remaining complete task episodes; obtain a new allocation')
    unavailable=[]
    for condition,suffix in [('base','-base'),('adapter','-lora')]:
        path=record_path(state,suite,key,condition)
        if path.exists():
            saved=read_json(path)
            if saved['status'] in ('predicted','graded'): continue
            if saved['status'] in ('started','interrupted'):
                unavailable.append(condition)
                continue
            raise ValueError('Unrecognized attempt state; preserving record: '+str(path))
        model=health['model']+suffix
        write_json(path,{'instance_id':key,'condition':condition,'status':'started','run':str(run.path.relative_to(ROOT))})
        with Run('benchmark_agent',{'instance_id':key,'condition':condition,'suite':suite}) as agent_run:
            os.environ['CS6158_CONDITION_ID']=agent_run.id
            public=agent_run.path/'agent_tasks.jsonl';write_jsonl(public,[public_instance(row)])
            config=agent_run.path/'config.toml'
            config.write_text(agent_config_toml(cfg,model,base_url),encoding='utf-8')
            try:
                agent_run.command([ROOT/'.envs/agent/bin/python',ROOT/'scripts/openhands_entry.py',
                                   '--tasks',public,'--output',agent_run.path/'openhands','--run-id',agent_run.id,
                                   '--llm-config-file',config,'--max-steps',str(cfg['max_steps']),
                                   '--timeout',str(cfg['task_timeout_seconds'])],cwd=ROOT/'vendor/SWE-Gym-OpenHands',
                                   guard=StorageGuard(),timeout=cfg['task_timeout_seconds']+300)
                outputs=list((agent_run.path/'openhands').rglob('output.jsonl'))
                if len(outputs)!=1: raise ValueError('Expected one OpenHands output artifact')
                rows=list(read_jsonl(outputs[0]))
                if len(rows)!=1 or rows[0][1]['instance_id']!=key: raise ValueError('Agent task coverage mismatch')
                output=rows[0][1]
                if not isinstance(output.get('history'),list) or not output['history']:
                    reason=output.get('error') or 'Agent produced no trajectory'
                    write_json(path,{'instance_id':key,'condition':condition,'status':'interrupted',
                                     'error':reason,'agent_run':str(agent_run.path.relative_to(ROOT))})
                    agent_run.event('trajectory_unavailable',reason=reason)
                    unavailable.append(condition)
                    continue
                verify_worker_mapping(agent_run.path,entry)
                predictions=agent_run.path/'predictions.jsonl'
                exported=export_predictions(agent_run,outputs[0],predictions,model,{key})
                write_json(path,{'instance_id':key,'condition':condition,'status':'predicted',
                                 'prediction':exported[0],'predictions_file':str(predictions.relative_to(ROOT)),
                                 'agent_error':rows[0][1].get('error'),'agent_run':str(agent_run.path.relative_to(ROOT)),
                                 'prepared_image_identity':entry})
            except BaseException as exc:
                write_json(path,{'instance_id':key,'condition':condition,'status':'interrupted',
                                 'error':str(exc),'agent_run':str(agent_run.path.relative_to(ROOT))})
                raise
            finally:
                os.environ.pop('CS6158_CONDITION_ID',None)
                containers_for_run(agent_run.id)
    if unavailable:
        raise RuntimeError(f'{key}: incomplete attempts for {unavailable}; see preserved episode logs')


def grade(run,row,state,suite):
    key=row['instance_id']
    import docker
    client=docker.from_env(timeout=60)
    try: verify_prepared_images(client,read_json(record_path(state,suite,key)),key,runtime=False)
    finally: client.close()
    failures=[]
    for condition in ('base','adapter'):
        path=record_path(state,suite,key,condition)
        if suite=='development20' and (not path.exists() or read_json(path)['status'] in ('started','interrupted')):
            continue
        if not path.exists(): raise ValueError('No saved prediction for '+key+' / '+condition)
        item=read_json(path)
        if item['status']=='graded': continue
        if item['status']!='predicted': raise ValueError('Incomplete agent episode requires review')
        grade_run=None
        try:
            with Run('benchmark_grade',{'instance_id':key,'condition':condition,'suite':suite}) as grade_run:
                try: summary=grade_one(grade_run,row,item['prediction'])
                finally: containers_for_run(grade_run.id)
        except (ValueError,RuntimeError) as exc:
            if suite!='development20' or grade_run is None: raise
            item['grading_failure']={'run':str(grade_run.path.relative_to(ROOT)), 'error':str(exc)}
            write_json(path,item)
            failures.append(condition)
            continue
        item.pop('grading_failure',None)
        item.update(status='graded',resolved=key in summary['resolved_ids'],grader=str(grade_run.path.relative_to(ROOT)))
        write_json(path,item)
    if failures:
        raise RuntimeError(f'{key}: grading failed for {failures}; see condition records')


def cleanup(run,row,state,suite):
    key=row['instance_id'];path=record_path(state,suite,key)
    if not path.exists(): return
    for condition in ('base','adapter'):
        result=record_path(state,suite,key,condition)
        if not result.exists() or read_json(result).get('status')!='graded':
            raise ValueError('Keep task images until both conditions have been graded')
    import docker
    client=docker.from_env(timeout=120)
    try:
        item=read_json(path);removed=[]
        for image_id in sorted(item['new_image_ids'],key=lambda key:key!=item['runtime_image_id']):
            if os.environ.get('SWE_STUDY_CONTAINER_ENGINE')=='podman-hpc':
                try: run.command(['podman-hpc','rmsqi',image_id],timeout=120)
                except RuntimeError as exc: run.event('squashed_image_preserved',image_id=image_id,error=str(exc))
            try:
                client.images.remove(image_id,force=False,noprune=True);removed.append(image_id)
            except docker.errors.ImageNotFound: continue
            except docker.errors.APIError as exc: run.event('image_preserved',image_id=image_id,error=str(exc))
        item['removed_image_ids']=removed;write_json(path,item)
        print('Removed only newly created, unused task images:',removed)
    finally: client.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['plan','prepare','predict','grade','summary','cleanup'])
    parser.add_argument('--suite',choices=['development','development20','final'],default='development')
    parser.add_argument('--state',default='results/benchmark_3b')
    parser.add_argument('--adapter',default='checkpoints/cloud/qwen-3b-32k-1gpu-step-resume-v1')
    parser.add_argument('--instance-id')
    parser.add_argument('--max-tasks',type=int,default=1)
    parser.add_argument('--base-url',default='http://127.0.0.1:8615/v1')
    args=parser.parse_args();setup_environment()
    if args.max_tasks<1: parser.error('--max-tasks must be positive')
    with Run('cloud_benchmark_'+args.command,vars(args)) as run,study_lock(args.state):
        identity,rows,budgets=initialize_study(args.state,args.adapter,args.suite)
        if args.instance_id:
            rows=[row for row in rows if row['instance_id']==args.instance_id]
            if not rows: raise ValueError('Requested task is outside the frozen suite')
        if args.command in ('plan','summary'):
            ids=identity[f'frozen_{args.suite}_ids']
            summary=study_summary(args.state,args.suite,ids)
            write_json(local_path(args.state)/args.suite/'summary.json',summary)
            print(json.dumps(summary,indent=2));print('Task budgets:',budgets)
            return
        from swe_study.docker_storage import require_storage
        require_storage();done=0
        for row in rows:
            key=row['instance_id']
            statuses=[read_json(record_path(args.state,args.suite,key,condition)).get('status')
                      if record_path(args.state,args.suite,key,condition).exists() else None
                      for condition in ('base','adapter')]
            if args.command in ('prepare','predict','grade') and statuses==['graded','graded']: continue
            if args.command=='prepare' and record_path(args.state,args.suite,key).exists():
                # prepare() also checks whether the cached image IDs still exist.
                pass
            if args.command=='predict' and all(status in ('predicted','graded') for status in statuses): continue
            if args.command=='grade':
                if args.suite=='development20' and 'predicted' not in statuses: continue
                if args.suite!='development20' and not all(status in ('predicted','graded') for status in statuses): continue
            if args.command=='cleanup' and statuses!=['graded','graded']: continue
            globals()[args.command](run,row,args.state,args.suite,*([identity,args.base_url] if args.command=='predict' else []))
            done+=1
            if done>=args.max_tasks: break
        print('Tasks processed:',done)


if __name__=='__main__':main()
