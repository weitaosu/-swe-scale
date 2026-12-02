#!/usr/bin/env python3
"""Regrade the six completed development20 conditions without regenerating predictions."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"vendor/SWE-bench")]
from cloud_benchmark import containers_for_run, verify_prepared_images
from partial_report import patch_collection_failure, rubric_identity
from swe_study.audit import Run
from swe_study.benchmark import suite_rows, verify_worker_mapping
from swe_study.common import canonical_hash, local_path, read_json, read_jsonl, setup_environment, write_json, write_jsonl
from swe_study.docker_storage import require_storage
from swe_study.evaluation import normalize_patch_transport, validate_grader_report
from swe_study.partial_grading import score_cases
from swe_study.pytest_parameters import parameter_statuses
from swe_study.storage import StorageGuard
from swebench.harness.grading import get_logs_eval
from swebench.harness.utils import make_test_spec


def audit_case_lines(index, kind, log, expected):
    """Independently look up *whole* IDs and module-error lines in raw output."""
    path = local_path(log)
    relpath = str(path.relative_to(ROOT))
    digest = canonical_hash(expected)
    if relpath in index:
        if (index[relpath]["kind"], index[relpath]["cases_sha256"]) != (kind, digest):
            raise ValueError("Inconsistent use of the same test log: "+relpath)
        return
    _, start, text = path.read_text(errors="replace").partition(">>>>> Start Test Output")
    text, end, _ = text.partition(">>>>> End Test Output")
    if not (start and end):
        raise ValueError("Incomplete test output: "+relpath)
    names = set(expected) | {case.split("::")[0] for case in expected}
    found = {}
    for line in text.splitlines():
        status, _, detail = line.partition(" ")
        if status not in {"PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL", "XPASS"}:
            continue
        # Match an entire logged ID before accepting a failure-reason suffix.
        if detail not in names:
            candidates = [name for name in names if detail.startswith(name+" - ")]
            if not candidates:
                continue
            detail = max(candidates,key=len)
        if detail in found and status != found[detail]:
            raise ValueError(f"Conflicting case lines for {detail} in {relpath}")
        found[detail] = status
    for case, recorded in expected.items():
        state = found.get(case)
        if state is None:
            state = "COLLECTION_ERROR" if found.get(case.split("::")[0]) == "ERROR" else "NOT_OBSERVED"
        if state != recorded:
            raise ValueError(f"{relpath}: {case}: raw output {state}, graded {recorded}")
    index[relpath] = {"kind":kind, "cases_sha256":digest, "statuses":dict(Counter(expected.values()))}


def replay_condition(run, client, folder, dataset, episodes, size, condition, evidence_index):
    short = {"1.5B":"15b", "3B":"3b", "7B":"7b"}[size]
    state = ROOT/f"results/partial_eval_tool_guide_v2_{short}/development20/tasks"
    predictions = {}
    for key in dataset:
        episode = episodes[key]
        item = read_json(state/key/(condition+".json"))
        prepared = item["prepared_image_identity"]
        verify_prepared_images(client, prepared, key, runtime=False)
        verify_worker_mapping(item["agent_run"], prepared)
        pred, = [p for _,p in read_jsonl(local_path(item["grader"])/"predictions.jsonl")]
        normalized, _ = normalize_patch_transport(item["prediction"]["model_patch"])
        if (item["status"] != "graded" or episode["grader"] != item["grader"] or
                episode["agent_run"] != item["agent_run"] or pred["instance_id"] != key or
                pred != {**item["prediction"], "model_patch":normalized} or episode["base_image_id"] != prepared["base_image_id"]):
            raise ValueError("Prediction or preparation mismatch: "+key)
        predictions[key] = pred
    write_json(folder/"tasks.json", list(dataset.values()))
    write_jsonl(folder/"predictions.jsonl", predictions.values())
    try:
        run.command([sys.executable,ROOT/"scripts/swebench_entry.py","--dataset_name",folder/"tasks.json",
                     "--predictions_path",folder/"predictions.jsonl","--run_id",run.id,"--max_workers","1"],
                    cwd=folder,guard=StorageGuard(),timeout=7200)
    finally:
        containers_for_run(run.id)
    logs = folder/"logs/evaluation"/run.id
    official = read_json(logs/"results.json")
    validate_grader_report(official,set(dataset))
    enriched = {r["instance_id"]:r for r in read_json(folder/"grading_dataset_enriched.json")}
    records = []
    for key,pred in predictions.items():
        old = episodes[key]
        patch = pred["model_patch"]
        if bool(patch) == (key in official["empty_patch_ids"]) or key in official["infra_failure_ids"]:
            raise ValueError("Unexpected replay classification: "+key)
        control = read_json(old["calibration"])
        if (control["instance_id"],control["image"],control["kind"]) != (key,old["base_image_id"],"untouched"):
            raise ValueError("Invalid unchanged-checkout evidence: "+key)
        targets = {k:v["before"] for k,v in old["targets"].items()}
        if old.get("gold_log"):
            before = {**dict.fromkeys(old["regression_cases"], "PASSED"), **targets}
            audit_case_lines(evidence_index, "untouched", control["log"], before)
            audit_case_lines(evidence_index, "gold", old["gold_log"], dict.fromkeys(before, "PASSED"))
        if patch:
            log = logs/pred["model_name_or_path"].replace("/","__")/key/"test_output.txt"
            prepared = read_json(state/key/(condition+".json"))["prepared_image_identity"]
            if (enriched[key]["image"] != prepared["base_image"] or
                    ">>>>> Applied Patch:" not in log.with_name("run_instance.log").read_text()):
                raise ValueError("Replay did not apply the saved patch on its prepared image: "+key)
            statuses, found = get_logs_eval(make_test_spec(enriched[key]),str(log))
            if not found and not patch_collection_failure(log,patch):
                raise ValueError("No attributable test output: "+str(log))
            statuses = parameter_statuses(log,old.get("expanded_pytest_ids",{}),statuses)
            evidence = str(log.relative_to(ROOT))
        else:
            evidence = old["calibration"]
            statuses = parameter_statuses(control["log"],old.get("expanded_pytest_ids",{}),control["statuses"])
        scored = score_cases(targets, old["regression_cases"], statuses)
        if patch and old.get("gold_log"):
            after = {**scored["regression_cases"], **{k:v["after"] for k,v in scored["targets"].items()}}
            audit_case_lines(evidence_index, "prediction", evidence, after)
        resolved = key in official["resolved_ids"]
        differences = [field for field in scored if scored[field] != old[field]]
        if resolved != old["official_resolved"]:
            differences.append("official_resolved")
        records.append({"instance_id":key,"size":size,"condition":condition,
                        "patch_sha256":hashlib.sha256(patch.encode()).hexdigest(),"official_resolved":resolved,
                        "grading_evidence":"patch executed" if patch else "empty; matched executed untouched control",
                        "evidence":evidence,**scored,"differences":differences})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",required=True,help="A completed tool-guide-v2 partial report directory")
    args = parser.parse_args()
    setup_environment()
    source = local_path(args.report)
    summary = read_json(source/"summary.json")
    if summary["inference_protocol"] != "tool-guide-v2" or summary["rubric_hash"] != rubric_identity():
        raise ValueError("Replay requires matching inference and scoring protocols")
    rows = read_json(source/"episodes.json")
    dataset = {r["instance_id"]:r for r in suite_rows("development20")}
    sizes = ("1.5B","3B","7B")
    expected = {(size,c,k) for k in dataset for size in sizes for c in ("base","adapter")}
    if len(rows)!=len(expected) or {(r["size"],r["condition"],r["instance_id"]) for r in rows if r["status"]=="graded"}!=expected:
        raise ValueError("Replay requires the complete panel")
    import docker
    with Run("development20_official_replay",vars(args)) as run, closing(docker.from_env()) as client:
        require_storage()
        results, evidence_index = [], {}
        for size in sizes:
            for condition in ("base","adapter"):
                group = {r["instance_id"]:r for r in rows if r["size"]==size and r["condition"]==condition}
                results.extend(replay_condition(run,client,run.path/(size+"-"+condition),dataset,group,size,condition,evidence_index))
                write_json(run.path/"episodes.json",results)
        differences = [r for r in results if r["differences"]]
        write_json(run.path/"raw_case_audit.json", evidence_index)
        write_json(run.path/"validation.json",{"episodes":len(results),"source_report":str(source.relative_to(ROOT)),
                   "patches_executed":sum(r["grading_evidence"]=="patch executed" for r in results),
                   "raw_case_logs_checked":dict(Counter(e["kind"] for e in evidence_index.values())),
                   "changed_episodes":len(differences),"real_predictions_only":True})
        if differences:
            raise ValueError("Replay disagreed with earlier grades; inspect episodes.json")
        print("All official verdicts and calibrated case outcomes reproduced.")


if __name__ == "__main__":
    main()
