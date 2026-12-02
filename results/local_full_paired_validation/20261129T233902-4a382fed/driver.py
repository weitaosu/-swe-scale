import json,signal,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import assert_local_port_available,write_json,sha256_file
from swe_study.storage import StorageGuard
from swe_study.benchmark import initialize_study

adapter='checkpoints/cloud/qwen-1.5b-32k-61871419'
state='results/benchmark_local_15b_context_v2'
tasks=json.loads((ROOT/'manifests/dev_tasks.json').read_text())['instance_ids']
with Run('local_full_paired_validation',{'adapter':adapter,'state':state,'tasks':tasks,
         'scope':'Complete frozen-five paired 1.5B comparison; existing first task retained'}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    initialize_study(state,adapter,'development')
    for task in tasks:
        prepared=json.loads((ROOT/state/'development/tasks'/task/'prepared.json').read_text())
        assert prepared['gold_passed']
    assert sha256_file(ROOT/adapter/'adapter_model.safetensors')=='bb291c3a3fbbabaeba7e8f862f58a5865937738b1b97324a9a82c49225acdf2f'
    assert_local_port_available(8615)
    server=None;errors={}
    try:
        with (run.path/'server.stdout.log').open('w') as out,(run.path/'server.stderr.log').open('w') as err:
            server=subprocess.Popen([ROOT/'.envs/train/bin/python',ROOT/'.cache/tmp/serve_local_context.py'],cwd=ROOT,stdout=out,stderr=err)
            run.event('owned_server_started',pid=server.pid)
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                if server.poll() is not None:raise RuntimeError('Local model server failed; inspect its logs')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8615/health',timeout=2) as response:health=json.load(response)
                    break
                except (OSError,TimeoutError):time.sleep(1)
            else:raise TimeoutError('Model server readiness timeout')
            assert health['context_policy']=='history-window-v2' and health['paired']
            assert health['adapter_weights_sha256']=='bb291c3a3fbbabaeba7e8f862f58a5865937738b1b97324a9a82c49225acdf2f'
            write_json(run.path/'health.json',health)
            print('REAL PAIRED MODEL READY',flush=True)
            for task in tasks:
                try:
                    for stage in ('predict','grade'):
                        run.command([ROOT/'.envs/eval/bin/python',ROOT/'scripts/cloud_benchmark.py',stage,
                                     '--adapter',adapter,'--suite','development','--state',state,
                                     '--instance-id',task,'--max-tasks','1','--base-url','http://127.0.0.1:8615/v1'],
                                    guard=StorageGuard(),timeout=4400)
                    records={condition:json.loads((ROOT/state/'development/tasks'/task/(condition+'.json')).read_text()) for condition in ('base','adapter')}
                    print('GRADED',task,json.dumps({c:{'resolved':r.get('resolved'),'error':r.get('agent_error'),'patch_chars':len(r.get('prediction',{}).get('model_patch',''))} for c,r in records.items()}),flush=True)
                except Exception as exc:
                    errors[task]=str(exc);run.event('task_failed',task=task,error=str(exc));print('FAILED',task,str(exc)[-800:],flush=True)
            run.command([ROOT/'.envs/eval/bin/python',ROOT/'scripts/cloud_benchmark.py','summary',
                         '--adapter',adapter,'--suite','development','--state',state],guard=StorageGuard(),timeout=120)
            server_run=next(Path(line.removeprefix('Run log: ')) for line in (run.path/'server.stdout.log').read_text().splitlines() if line.startswith('Run log: '))
            report={'scope':'Frozen-five paired local 1.5B comparison','server_run':str(server_run.relative_to(ROOT)),
                    'errors':errors,'summary':json.loads((ROOT/state/'development/summary.json').read_text())}
            write_json(run.path/'validation.json',report)
            print(json.dumps(report,indent=2),flush=True)
            if errors:raise RuntimeError('Preserved task execution failures: '+', '.join(errors))
    finally:
        if server is not None:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:server.wait(20)
                except subprocess.TimeoutExpired:
                    server.terminate()
                    try:server.wait(5)
                    except subprocess.TimeoutExpired:server.kill();server.wait()
            run.event('owned_server_stopped',pid=server.pid,returncode=server.returncode)
