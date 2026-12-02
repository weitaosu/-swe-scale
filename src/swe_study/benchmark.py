"""Frozen development/final selection and resumable paired benchmark records."""
import json
from pathlib import Path
from .common import ROOT, canonical_hash, local_path, read_json, sha256_file, write_json, write_jsonl
from .data import records
from .evaluation import public_instance, validate_grader_report, normalize_patch_transport


def suite_rows(suite):
    suites={"development":("dev_tasks.json",5),"final":("eval_100.json",100),
            "development20":("development20_v1.json",20)}
    if suite not in suites: raise ValueError("Unknown benchmark suite")
    name,expected=suites[suite]
    ids=read_json("manifests/"+name)["instance_ids"]
    if len(ids)!=expected or len(set(ids))!=expected: raise ValueError("Frozen suite denominator changed")
    source="verified" if suite=="final" else "dev"
    wanted=set(ids);by_id={}
    for row,_ in records("data/raw/swebench/"+source):
        if row["instance_id"] in wanted:
            if row["instance_id"] in by_id: raise ValueError("Duplicate task dataset row")
            by_id[row["instance_id"]]=row
    if set(by_id)!=wanted: raise ValueError("Frozen task metadata is incomplete")
    return [by_id[key] for key in ids]


def protocol_identity(adapter):
    import yaml
    metadata=read_json(local_path(adapter)/"experiment.json")
    cfg=yaml.safe_load(local_path("configs/agent.yaml").read_text())
    return {"adapter":str(local_path(adapter).relative_to(ROOT)),"model":metadata["config"]["model"],
            "adapter_weights_sha256":sha256_file(local_path(adapter)/"adapter_model.safetensors"),
            "agent_config":cfg,"source_repositories":read_json("manifests/source_repositories.json"),
            "frozen_development_ids":read_json("manifests/dev_tasks.json")["instance_ids"],
            "frozen_final_ids":read_json("manifests/eval_100.json")["instance_ids"],
            "runtime_overlay_sha256":sha256_file(local_path("src/swe_study/runtime.py")),
            "model_manifest_sha256":sha256_file(local_path("manifests/model_files.json")),
            "dataset_manifest_sha256":sha256_file(local_path("manifests/dataset_files.json")),
            "agent_environment_sha256":sha256_file(local_path("manifests/agent_packages.freeze.txt")),
            "grader_environment_sha256":sha256_file(local_path("manifests/eval_packages.freeze.txt")),
            "server_sha256":sha256_file(local_path("src/swe_study/serving.py")),
            "context_window_sha256":sha256_file(local_path("src/swe_study/context_window.py")),
            "container_environment_sha256":sha256_file(local_path("cloud/nersc/container_env.sh")),
            "container_network_sha256":sha256_file(local_path("cloud/nersc/containers-network.toml")),
            "container_options_sha256":sha256_file(local_path("src/swe_study/container_options.py")),
            "container_archives_sha256":sha256_file(local_path("src/swe_study/container_archives.py")),
            "container_cli_sha256":sha256_file(local_path("cloud/nersc/podman-bin/docker")),
             "agent_entry_sha256":sha256_file(local_path("scripts/openhands_entry.py")),
             "worker_cleanup_sha256":sha256_file(local_path("scripts/owned_runtime_entry.py")),
            "agent_protocol_sha256":sha256_file(local_path("src/swe_study/agent_protocol.py")),
            "task_checkout_sha256":sha256_file(local_path("src/swe_study/task_checkout.py")),
            "grader_entry_sha256":sha256_file(local_path("scripts/swebench_entry.py")),
            "attempt_policy":"one recorded agent episode per condition/task; no automatic retries",
            "paired_model_precision":"NF4 frozen weights, FP32 unquantized layers, BF16 autocast",
            "metrics":"resolved/frozen denominator; errors and incomplete IDs reported separately"}


def initialize_study(state,adapter,suite):
    state=local_path(state);identity=protocol_identity(adapter)
    if suite=="development20":
        identity["frozen_development20_ids"]=read_json("manifests/development20_v1.json")["instance_ids"]
        identity["development20_manifest_sha256"]=sha256_file(ROOT/"manifests/development20_v1.json")
    path=state/"protocol.json"
    if path.exists() and read_json(path)!=identity: raise ValueError("Study protocol changed; existing records preserved")
    if not path.exists(): write_json(path,identity)
    rows=suite_rows(suite);folder=state/suite;folder.mkdir(parents=True,exist_ok=True)
    budgets=folder/"task_budgets.jsonl"
    content="".join(json.dumps({"instance_id":r["instance_id"],"problem_statement":r["problem_statement"]},ensure_ascii=False)+"\n" for r in rows)
    if budgets.exists() and budgets.read_text()!=content: raise ValueError("Frozen task budget file changed")
    if not budgets.exists(): budgets.write_text(content)
    if suite=="final":
        dev=study_summary(state,"development",identity["frozen_development_ids"])
        if not dev["complete"] or any(dev[condition]["blocking_agent_errors"] for condition in ("base","adapter")):
            raise ValueError("Complete the frozen-five paired development run and inspect its errors before final evaluation")
    return identity,rows,budgets


def record_path(state,suite,task_id,condition=None):
    return local_path(state)/suite/"tasks"/task_id/(condition+".json" if condition else "prepared.json")


def verify_worker_mapping(agent,prepared):
    """Compare the isolated worker's launch evidence to its preparation receipt."""
    path=local_path(agent)/'openhands/task_image_mapping.json'
    evidence=read_json(path)
    legacy=('docker.io/xingyaoww/sweb.eval.x86_64.'+prepared['instance_id'].replace('__','_s_')).lower()
    if (evidence.get('mapping')!={legacy:prepared['base_image']} or
            evidence.get('runtime_images')!={legacy:prepared['runtime_image']}):
        raise ValueError(f'Worker selected an image mapping different from the preparation: {path}')


def is_model_failure(error):
    """Recognize bounded agent outcomes without masking API/tool failures."""
    import re
    if error=='Agent got stuck in a loop':return True
    if not isinstance(error,str):return False
    limit=re.fullmatch(r'Agent reached maximum iteration in headless mode\. Current iteration: ([0-9]+(?:\.[0-9]+)?), max iteration: ([0-9]+(?:\.[0-9]+)?)',error)
    return bool(limit and float(limit[1])>=float(limit[2])>0)


def study_summary(state,suite,ids):
    result={"suite":suite,"denominator":len(ids),"complete":True}
    for condition in ("base","adapter"):
        resolved=[];incomplete=[];errors=[];completed=[]
        for key in ids:
            path=record_path(state,suite,key,condition)
            row=read_json(path) if path.exists() else {}
            if row.get("status")!="graded": incomplete.append(key)
            else:
                completed.append(key)
                if row["resolved"]: resolved.append(key)
                if row.get("agent_error"): errors.append({"instance_id":key,"error":row["agent_error"]})
        result[condition]={"completed":len(completed),"resolved":len(resolved),"resolved_ids":resolved,
                           "incomplete_ids":incomplete,"agent_errors":errors,
                           "model_failures":[item for item in errors if is_model_failure(item['error'])],
                           "blocking_agent_errors":[item for item in errors if not is_model_failure(item['error'])],
                           "resolved_percent_of_frozen_tasks":100*len(resolved)/len(ids)}
        result["complete"] &= not incomplete
    result['valid_comparison']=bool(result['complete'] and not any(result[c]['blocking_agent_errors'] for c in ('base','adapter')))
    if result["valid_comparison"]:
        result["adapter_minus_base_percentage_points"]=result["adapter"]["resolved_percent_of_frozen_tasks"]-result["base"]["resolved_percent_of_frozen_tasks"]
    elif not result['complete']:
        result["note"]="Partial run. Do not report these counts as a completed benchmark result."
    else:result['note']='Coverage is complete but blocking agent/protocol errors require review; do not report this as a validated comparison.'
    return result


def grader_failure_details(run,reason,report=None):
    """Surface the official per-instance failure instead of hiding it in a summary."""
    root=run.path.resolve();logs=[]
    candidates=sorted(run.path.rglob('run_instance.log'))+sorted(run.path.rglob('test_output.txt'))
    candidates += sorted(run.path.glob('command-*.stderr.log'))+sorted(run.path.glob('command-*.stdout.log'))
    for path in candidates[:12]:
        if not path.resolve().is_relative_to(root) or not path.is_file(): continue
        # Bound reads as well as printed output; test logs can be very large.
        with path.open('rb') as handle:
            handle.seek(0,2);handle.seek(max(0,handle.tell()-16000))
            tail='\n'.join(handle.read().decode('utf-8',errors='replace').splitlines()[-60:])[-8000:]
        if tail.strip(): logs.append({'path':str(path.relative_to(run.path)),'tail':tail})
    details={'reason':str(reason),'official_summary':report,'log_tails':logs,
             'scope':'Grader diagnostics only; no retries or changes to scoring'}
    write_json(run.path/'grader_failure.json',details)
    print('Official grader failure details:')
    print(json.dumps(details,indent=2))
    run.event('official_grader_failed',reason=str(reason),diagnostic_file=str(run.path/'grader_failure.json'))


def grade_one(run,row,prediction,control=None):
    """Use the pinned official task-repository grader, keeping gold grader-only."""
    dataset=run.path/"grading_dataset.json";write_json(dataset,[row])
    patch,transport=normalize_patch_transport(prediction['model_patch'])
    write_json(run.path/"patch_transport.json",{'instance_id':row['instance_id'],**transport,
               'saved_prediction_unchanged':True})
    predictions=run.path/"predictions.jsonl"
    write_jsonl(predictions,[{**prediction,'model_patch':patch}])
    command=[str(ROOT/".envs/eval/bin/python"),str(ROOT/"scripts/swebench_entry.py"),
             "--dataset_name",str(dataset),"--predictions_path",str(predictions),
             "--max_workers","1","--run_id",run.id,"--instance_ids",row["instance_id"]]
    from .storage import StorageGuard
    try: run.command(command,cwd=run.path,guard=StorageGuard(),timeout=3600)
    except RuntimeError as exc:
        grader_failure_details(run,exc)
        raise
    reports=[]
    for candidate in run.path.rglob("*.json"):
        try: value=json.loads(candidate.read_text())
        except (ValueError,UnicodeDecodeError): continue
        if isinstance(value,dict) and "resolved_ids" in value and "total_instances" in value:
            reports.append((candidate,value))
    if len(reports)!=1:
        grader_failure_details(run,'Expected one official grader summary')
        raise ValueError("Expected one official grader summary; inspect grader_failure.json")
    try: summary=validate_grader_report(reports[0][1],{row["instance_id"]},control)
    except ValueError as exc:
        grader_failure_details(run,exc,reports[0][1])
        raise ValueError(str(exc)+'; inspect '+str(run.path/'grader_failure.json')) from exc
    write_json(run.path/"grade_validation.json",summary)
    return summary
