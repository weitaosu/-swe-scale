import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import write_json,sha256_file
from swe_study.storage import StorageGuard
from swe_study.docker_storage import record_storage,require_storage
import docker,yaml

state='results/benchmark_local_15b_context_v2'
adapter='checkpoints/cloud/qwen-1.5b-32k-61871419'
tasks=json.loads((ROOT/'manifests/dev_tasks.json').read_text())['instance_ids']
with Run('local_full_environment_preparation',{'state':state,'tasks':tasks}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    record_storage(run,json.loads((ROOT/'manifests/docker_storage.json').read_text())['physical_storage_path'])
    client=docker.from_env(timeout=120);errors={}
    try:
        for task in tasks:
            if (ROOT/state/'development/tasks'/task/'prepared.json').exists():continue
            print('PREPARING',task,flush=True)
            folder=ROOT/'vendor/swe-bench-tasks/tasks'/task
            image=yaml.safe_load((folder/'task.yaml').read_text())['image']
            overrides=json.loads((ROOT/'manifests/image_overrides.json').read_text())['overrides']
            image=overrides.get(task,{}).get('image',image)
            try:
                try:client.images.get(image)
                except docker.errors.ImageNotFound:
                    try:run.command(['docker','pull',image],guard=StorageGuard(),timeout=1800)
                    except RuntimeError:
                        if task!='sqlfluff__sqlfluff-2907':raise
                        buildx=json.loads((ROOT/'manifests/buildx.json').read_text())
                        import os
                        os.environ['DOCKER_CONFIG']=buildx['docker_config']
                        run.event('pinned_task_build',task=task,dockerfile_sha256=sha256_file(folder/'Dockerfile'))
                        run.command(['docker','buildx','build','--progress=plain','--load','--tag',image,str(folder)],guard=StorageGuard(),timeout=3600)
                    details=client.images.get(image)
                    write_json(run.path/(task+'_image.json'),{'id':details.id,'digests':details.attrs.get('RepoDigests'),'dockerfile_sha256':sha256_file(folder/'Dockerfile')})
                run.command([ROOT/'.envs/eval/bin/python',ROOT/'scripts/cloud_benchmark.py','prepare',
                             '--state',state,'--adapter',adapter,'--suite','development',
                             '--instance-id',task,'--max-tasks','1'],guard=StorageGuard(),timeout=4200)
                print('READY',task,flush=True)
            except Exception as exc:
                errors[task]=str(exc);run.event('task_preparation_failed',task=task,error=str(exc))
                print('PREPARATION FAILED',task,str(exc)[-600:],flush=True)
        write_json(run.path/'preparation_summary.json',{'errors':errors,'prepared':{task:(ROOT/state/'development/tasks'/task/'prepared.json').exists() for task in tasks}})
    finally:client.close()
    if errors:raise RuntimeError('Inspect preserved preparation failures: '+', '.join(errors))
