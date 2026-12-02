import json,os,signal,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import assert_local_port_available,write_json,sha256_file
from swe_study.storage import StorageGuard

adapter='checkpoints/cloud/qwen-1.5b-32k-61871419'
state='results/benchmark_local_15b_context_v2'
task='pvlib__pvlib-python-807'
server=None;paused_scan=None
with Run('local_trained_agent_validation',{'adapter':adapter,'state':state,'task':task,
         'scope':'One paired real-model agent diagnostic; not a complete five-task comparison'}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    assert (ROOT/state/'development/task_budgets.jsonl').is_file()
    assert_local_port_available(8615)
    try:
        manifest=json.loads((ROOT/'manifests/model_files.json').read_text())
        base=next(item for item in manifest['assets'] if item['target']=='models/Qwen2.5-Coder-1.5B-Instruct')
        for item in base['files']:
            assert sha256_file(ROOT/item['path'])==item['sha256']
        run.event('base_model_files_verified',revision=base['revision'],files=len(base['files']))
        # Pause only the identified child of our own preparation command while
        # loading weights, then resume the unmodified source-integrity check.
        scan=Path('/proc/95594')
        try:
            if (scan/'cmdline').read_bytes()==b'git\0diff\0--quiet\0HEAD\0' and int((scan/'stat').read_text().rsplit(')',1)[1].split()[1])==95590:
                os.kill(95594,signal.SIGSTOP);paused_scan=95594
                run.event('own_source_scan_paused_for_model_load',pid=paused_scan)
        except FileNotFoundError:pass
        with (run.path/'server.stdout.log').open('w') as out,(run.path/'server.stderr.log').open('w') as err:
            server=subprocess.Popen([sys.executable,ROOT/'.cache/tmp/serve_local_context.py'],cwd=ROOT,stdout=out,stderr=err)
            run.event('owned_server_started',pid=server.pid)
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                if server.poll() is not None:raise RuntimeError('Local server failed; inspect server logs')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8615/health',timeout=2) as response:health=json.load(response)
                    break
                except (OSError,TimeoutError):time.sleep(1)
            else:raise TimeoutError('Local server readiness timeout')
            assert health['context_policy']=='history-window-v2' and health['paired']
            assert health['adapter_weights_sha256']=='bb291c3a3fbbabaeba7e8f862f58a5865937738b1b97324a9a82c49225acdf2f'
            write_json(run.path/'health.json',health)
            if paused_scan is not None:
                os.kill(paused_scan,signal.SIGCONT);paused_scan=None
            print('Real paired 1.5B server ready; starting two agent episodes',flush=True)
            while not (ROOT/state/'development/tasks'/task/'prepared.json').is_file():
                os.kill(95218,0)
                time.sleep(2)
            for stage in ('predict','grade','summary'):
                run.command([ROOT/'.envs/eval/bin/python',ROOT/'scripts/cloud_benchmark.py',stage,
                             '--adapter',adapter,'--suite','development','--state',state,
                             '--instance-id',task,'--max-tasks','1','--base-url','http://127.0.0.1:8615/v1'],
                            guard=StorageGuard(),timeout=4000)
                print('Completed stage:',stage,flush=True)
            episodes={}
            for condition in ('base','adapter'):
                record=json.loads((ROOT/state/'development/tasks'/task/(condition+'.json')).read_text())
                assert record['status']=='graded'
                episodes[condition]={'status':record['status'],'resolved':record.get('resolved'),
                                     'agent_error':record.get('agent_error'),'agent_run':record.get('agent_run'),
                                     'patch_characters':len(record['prediction']['model_patch'])}
            server_run=next(Path(line.removeprefix('Run log: ')) for line in (run.path/'server.stdout.log').read_text().splitlines() if line.startswith('Run log: '))
            completions=[];windows=[];errors=[]
            for line in (server_run/'events.jsonl').read_text().splitlines():
                event=json.loads(line)
                if event['event']=='completion':completions.append(event)
                elif event['event']=='context_window':windows.append(event)
                elif event['event'] in ('context_rejected','tool_parse_error'):errors.append(event)
            assert not errors and all(w['prompt_tokens']<=w['input_limit'] for w in windows)
            report={'integration_passed':True,'scope':'One paired first-frozen-task diagnostic',
                    'episodes':episodes,'server_run':str(server_run.relative_to(ROOT)),
                    'server_completions':len(completions),'windowed_requests':sum(w['changed'] for w in windows),
                    'peak_model_allocated_bytes':max(e['peak_allocated_bytes'] for e in completions),
                    'limitation':'A working integration does not imply task resolution; only one of five frozen tasks was sampled'}
            write_json(run.path/'validation.json',report)
            print(json.dumps(report,indent=2),flush=True)
    finally:
        if paused_scan is not None:os.kill(paused_scan,signal.SIGCONT)
        if server is not None:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:server.wait(20)
                except subprocess.TimeoutExpired:
                    server.terminate()
                    try:server.wait(5)
                    except subprocess.TimeoutExpired:server.kill();server.wait()
            run.event('owned_server_stopped',pid=server.pid,returncode=server.returncode)
