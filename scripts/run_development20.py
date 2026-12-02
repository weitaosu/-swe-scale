#!/usr/bin/env python3
"""Run new, control-validated development20 tasks on a single local GPU."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from swe_study.audit import Run
from swe_study.common import assert_local_port_available, read_json, setup_environment, write_json
from cloud_benchmark import child_path, study_lock
from swe_study.storage import StorageGuard

ADAPTERS = {"15b":"checkpoints/cloud/qwen-1.5b-32k-61871419",
            "3b":"checkpoints/cloud/qwen-3b-32k-1gpu-step-resume-v1",
            "7b":"checkpoints/cloud/qwen-7b-32k-2gpu-step-resume-v1"}
PREP_STATE = "results/partial_v1_15b"
EVAL = ROOT/".envs/eval/bin/python"


@contextmanager
def local_server(run, size, folder):
    code = """import sys
sys.path.insert(0,'src')
from swe_study.audit import Run
from swe_study.common import read_json, setup_environment
from swe_study.serving import serve
setup_environment()
adapter,folder=sys.argv[1:]
with Run('development20_server',dict(adapter=adapter,folder=folder)) as run:
    serve(run,read_json(adapter+'/experiment.json')['config']['model'],adapter,paired=True,
          context_policy='history-window-v2',task_file=folder+'/task_budgets.jsonl',
          budget_ledger_dir=folder+'/token_ledgers')
"""
    with study_lock(ROOT/".cache/local-server-8615"), (run.path/(size+"-server.log")).open("w") as log:
        assert_local_port_available(8615)
        proc = subprocess.Popen([ROOT/".envs/train/bin/python","-c",code,ADAPTERS[size],folder],
                                cwd=ROOT, stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+600
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8615/health",timeout=3) as response:
                        health = json.load(response)
                except OSError:
                    time.sleep(1)
                    continue
                if health["adapter"] != ADAPTERS[size] or not health["paired"]:
                    raise RuntimeError("Unexpected model server")
                write_json(run.path/(size+"-health.json"),health)
                break
            else:
                raise RuntimeError("Paired model failed to start")
            yield
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:proc.wait(35)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",choices=ADAPTERS,action="append")
    parser.add_argument("--instance-id",action="append")
    args = parser.parse_args()
    setup_environment()
    manifest = read_json("manifests/development20_v1.json")
    selected = args.instance_id or manifest["instance_ids"]
    if not set(selected) <= set(manifest["instance_ids"]):
        parser.error("Only frozen development tasks are eligible")
    from partial_report import matching_calibration
    guard = StorageGuard()
    with Run("development20_matrix", vars(args)) as run:
        def execute(script, *arguments, timeout=4200):
            return run.command([EVAL, ROOT/"scripts"/script,*arguments],guard=guard,timeout=timeout)
        errors = {}
        chosen = args.size or ["15b","3b"]
        for size in chosen:
            state = "results/partial_eval_tool_guide_v2_"+size
            flags = ["--suite","development20","--state",state,"--adapter",ADAPTERS[size]]
            ready = []
            for key in selected:
                anchor = key in manifest["anchors"]
                source = "results/benchmark_local_15b_checkout_prompt_v1" if anchor else PREP_STATE
                source_suite = "development" if anchor else "development20"
                prepared = ROOT/source/source_suite/"tasks"/key/"prepared.json"
                if all((p:=ROOT/state/"development20/tasks"/key/(c+".json")).exists()
                       and read_json(p)["status"]=="graded" for c in ("base","adapter")):
                    continue
                try:
                    if prepared.is_file():
                        execute("reuse_task_preparation.py","--from-state",source,*flags,"--instance-id",key)
                    else:
                        execute("cloud_benchmark.py","prepare",*flags,"--instance-id",key,timeout=10800)
                    prepared = ROOT/state/"development20/tasks"/key/"prepared.json"
                    prep = read_json(prepared)
                    if matching_calibration(prep) is None:
                        execute("partial_report.py","calibrate","--prepared",prepared,timeout=7200)
                    ready.append(key)
                except (RuntimeError,ValueError) as exc:
                    errors[size+"/"+key]=str(exc)
            if ready:
                task_dir = ROOT/state/"development20/tasks"
                need_prediction = {key for key in ready if any(not (task_dir/key/(c+".json")).exists()
                                                                for c in ("base","adapter"))}
                server = local_server(run,size,ROOT/state/"development20") if need_prediction else nullcontext()
                with server:
                    for key in ready:
                        if key in need_prediction:
                            try:
                                execute("cloud_benchmark.py","predict",*flags,"--instance-id",key,timeout=4800)
                            except RuntimeError as exc:
                                errors[size+"/"+key+"/predict"]=str(exc)
                        try:
                            execute("cloud_benchmark.py","grade",*flags,"--instance-id",key,timeout=7800)
                        except RuntimeError as exc:
                            errors[size+"/"+key]=str(exc)
                        write_json(run.path/"errors.json",errors)
        write_json(run.path/"errors.json",errors)
        report = child_path(execute("partial_report.py","report","--tool-guide-v2",timeout=7200),
                            "development_partial_report")
        sizes = {"15b":"1.5B","3b":"3B","7b":"7B"}
        requested = {sizes[size] for size in chosen}
        episodes = [row for row in read_json(report/"episodes.json")
                    if row["size"] in requested and row["instance_id"] in selected]
        for row in episodes:
            if row["status"] != "graded":
                errors["/".join([row["size"],row["instance_id"],row["condition"]])] = row["reason"]
        write_json(run.path/"coverage.json",{"report":str(report.relative_to(ROOT)),"planned":len(set(selected))*2*len(requested),
                                             "graded":sum(row["status"]=="graded" for row in episodes)})
        write_json(run.path/"errors.json",errors)
        if errors:
            raise RuntimeError(f"{len(errors)} incomplete task/size pairs; see {run.path}/errors.json")


if __name__=="__main__":
    main()
