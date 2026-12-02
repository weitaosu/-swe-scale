#!/usr/bin/env python3
"""Calibrate task controls and report paired development grades from saved episodes."""
import argparse
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"vendor/SWE-bench")]
from swe_study.audit import Run
from swe_study.benchmark import is_model_failure, verify_worker_mapping
from swe_study.verification_commands import reproduction_commands
from swe_study.agent_traits import observed_traits
from swe_study.pytest_parameters import calibrated_parameters, parameter_statuses
from swe_study.common import canonical_hash, local_path, read_json, setup_environment, sha256_file, write_json
from swe_study.partial_grading import (
    EXTRA_TASK, RUBRIC, calibrated_cases, paired_summary, patch_metrics, score_cases,
    supplemental_spec, trace_metrics,
)
from swebench.harness.grading import get_logs_eval
from swebench.harness.utils import make_test_spec

SIZES = {"1.5B":"15b", "3B":"3b"}
MANIFEST = "manifests/development20_v1.json"


def patch_collection_failure(log, patch):
    text = log.read_text(errors="replace").partition(">>>>> Start Test Output")[2]
    output, end, tail = text.partition(">>>>> End Test Output")
    # The runner's stdout and shell xtrace (stderr) may be interleaved.
    if not end or not re.search(r"(?m)^>>>>> Test Exit Code: [1-5]$", text):
        return False
    added = {}
    for section in re.split(r"(?m)^diff --git ", patch):
        filename = re.search(r"(?m)^\+\+\+ b/(.+)$", section)
        if filename:
            added[filename[1]] = {line[1:].strip() for line in section.splitlines()
                                  if line.startswith("+") and not line.startswith("+++")}
    syntax = re.findall(r'(?m)^(?:E[ \t]+|[ \t]+)File "/testbed/([^"]+)", line \d+\n'
                        r'(?:(?:E[ \t]+|[ \t]+)[^\n]*\n){0,3}(?:E[ \t]+)?(?:IndentationError|SyntaxError|TabError):', output)
    names = re.findall(r"(?m)^([^:\n]+\.py):\d+: in <module>\n[ \t]+([^\n]+)\nE[ \t]+NameError:", output)
    attributable = any(path in added for path in syntax) or any(line.strip() in added.get(path,()) for path,line in names)
    return attributable and ">>>>> Applied Patch:" in log.with_name("run_instance.log").read_text()


def official(folder, key, patch=""):
    folder = local_path(folder)
    row, = read_json(folder/"grading_dataset_enriched.json")
    if row["instance_id"] != key:
        raise ValueError("Wrong grader evidence")
    log, = folder.rglob("test_output.txt")
    report = read_json(log.with_name("report.json"))[key]
    statuses, found = get_logs_eval(make_test_spec(row), str(log))
    if report.get("infra_failure") or not (found or (patch and patch_collection_failure(log, patch))):
        raise ValueError(f"Unusable official test output: {log}")
    return row, statuses, report, log


def rubric_identity():
    paths = [MANIFEST, "scripts/partial_control.py", "src/swe_study/partial_grading.py"]
    return canonical_hash({path:sha256_file(ROOT/path) for path in paths})


def matching_calibration(prep):
    signature = rubric_identity()
    for path in sorted((ROOT/"results/development_partial_calibrate").glob("*/calibration.json"),reverse=True):
        record = read_json(path)
        if (record["instance_id"] == prep["instance_id"] and record["image"] == prep["base_image_id"]
                and record["gold_control"] == prep["gold_control"] and record["rubric_hash"] == signature):
            return path
    return None


def control(run, prepared, extra=None, episode=None):
    args = [sys.executable, ROOT/"scripts/partial_control.py", "--prepared", prepared]
    if extra:
        args += ["--extra", extra]
    if episode:
        args += ["--episode", episode]
    from swe_study.storage import StorageGuard
    rec = run.command(args, guard=StorageGuard(), timeout=2000)
    path, = [local_path(line.removeprefix("Run log: "))/"observed.json"
             for line in Path(rec["stdout_path"]).read_text().splitlines() if line.startswith("Run log: ")]
    return path


def calibrate(run, prepared_path, baseline_path=None):
    prep = read_json(prepared_path)
    key = prep["instance_id"]
    if not prep["passed"] or not prep["gold_passed"]:
        raise ValueError("Missing preparation or gold control")
    row, gold, gold_report, gold_log = official(prep["gold_control"], key)
    if not gold_report["resolved"]:
        raise ValueError("Gold control did not resolve the issue")
    if row["image"] != prep["base_image"]:
        raise ValueError("Gold control used a different task image")
    path = local_path(baseline_path) if baseline_path else control(run, prepared_path)
    before = read_json(path)
    if (before["instance_id"], before["image"], before["kind"]) != (key, prep["base_image_id"], "untouched"):
        raise ValueError("Baseline identity mismatch")
    targets, maintenance = calibrated_cases(row, before["statuses"], gold)
    info = {"rubric":RUBRIC, "rubric_hash":rubric_identity(), "instance_id":key, "image":before["image"],
            "targets":targets, "maintained":maintenance, "baseline":str(path.relative_to(ROOT)),
            "gold_log":str(gold_log.relative_to(ROOT)), "gold_control":prep["gold_control"],
            "declared_targets":len(row["FAIL_TO_PASS"]), "declared_regression_checks":len(row["PASS_TO_PASS"])}
    if key == EXTRA_TASK:
        baseline = control(run, prepared_path, "baseline")
        reference = control(run, prepared_path, "gold")
        spec = supplemental_spec(make_test_spec(row))
        checks = spec.FAIL_TO_PASS
        if not all(read_json(baseline)["statuses"].get(c) == "FAILED" and
                   read_json(reference)["statuses"].get(c) == "PASSED" for c in checks):
            raise ValueError("Supplemental checks failed discrimination controls")
        info.update(extra_targets=checks, extra_baseline=str(baseline.relative_to(ROOT)),
                    extra_gold=str(reference.relative_to(ROOT)))
    write_json(run.path/"calibration.json", info)
    return info


def grade_saved(run, episode, calibration):
    item = read_json(episode)
    prep = item["prepared_image_identity"]
    key = item["instance_id"]
    if (item["status"] != "graded" or prep["base_image_id"] != calibration["image"]
            or calibration["instance_id"] != key or prep["gold_control"] != calibration["gold_control"]
            or calibration["rubric_hash"] != rubric_identity()):
        raise ValueError("Episode and task controls do not match")
    grader = local_path(item["grader"])
    prediction, = [json.loads(line) for line in (grader/"predictions.jsonl").read_text().splitlines()]
    from swe_study.evaluation import normalize_patch_transport
    patch = normalize_patch_transport(item["prediction"]["model_patch"])[0]
    if prediction != {**item["prediction"], "model_patch":patch}:
        raise ValueError("Graded patch and saved prediction disagree")
    official_summary = read_json(grader/"grade_validation.json")
    if not official_summary["passed"] or item["resolved"] != (key in official_summary["resolved_ids"]):
        raise ValueError("Official grader coverage mismatch")
    agent = local_path(item["agent_run"])
    agent_meta = read_json(agent/"run.json")
    output, = agent.rglob("output.jsonl")
    agent_output = json.loads(output.read_text())
    history = agent_output.get("history")
    if not isinstance(history,list) or not history:
        history = None
    suite_dir = episode.parents[2]
    ledger = read_json(suite_dir/"token_ledgers"/(item["condition"]+"_task_tokens.json"))
    tokens = ledger["completion_tokens_by_task"].get(key)
    stop = item.get("agent_error")
    limit = ledger["limit_per_task"]
    budget = bool(stop and "429" in stop and "Frozen task completion-token budget exhausted" in stop
                  and tokens == limit)
    blocking = bool(stop and not budget and not is_model_failure(stop))
    repo = (agent_output.get("instance") or {}).get("repo") or key.replace("__","/").rsplit("-",1)[0]
    info = {"official_resolved":item["resolved"], "instance_id":key, "condition":item["condition"],
             "patch":patch_metrics(patch, repo),
            "trace":trace_metrics(history) if history is not None else None, "stop":stop, "verified_token_limit":budget,
            "tokens_generated":tokens, "episode_seconds":agent_meta["elapsed_seconds"],
            "agent_run":item["agent_run"], "grader":item["grader"], "calibration":calibration["baseline"],
            "base_image_id":prep["base_image_id"], "runtime_image_id":prep["runtime_image_id"]}
    if blocking:
        return {**info, "status":"incomplete", "reason":stop}
    if history is None:
        return {**info,"status":"incomplete","reason":"Missing agent trajectory"}
    try:
        verify_worker_mapping(agent,prep)
    except (ValueError,FileNotFoundError) as exc:
        return {**info,"status":"incomplete","reason":str(exc)}
    info["trace"]["observed_reproduction_commands"] = reproduction_commands(history)
    targets, maintained, before, parameters = calibrated_parameters(calibration)
    info["expanded_pytest_ids"] = parameters
    info["gold_control"] = calibration["gold_control"]
    info["gold_log"] = calibration["gold_log"]
    info["calibrated_before_id_expansion"] = {"targets":len(calibration["targets"]),
                                              "regression_checks":len(calibration["maintained"])}
    package_files = {p for p,kind in info["patch"]["files"].items() if kind=="package_source"}
    reference, = read_json(local_path(calibration["gold_control"])/"grading_dataset_enriched.json")
    reference_files = patch_metrics(reference["patch"],repo)["files"]
    info["patch"]["reference_package_overlap"] = sorted(package_files.intersection(reference_files))
    info["traits"] = observed_traits(history,repo,package_files)
    status = before
    stage = "empty; unchanged checkout inferred from executed control"
    if patch:
        row, status, report, log = official(grader, key, patch)
        if row["image"] != prep["base_image"]:
            raise ValueError("Prediction graded with different task image")
        if report["resolved"] != item["resolved"]:
            raise ValueError("Per-task verdict mismatch")
        text = log.read_text(errors="replace").partition(">>>>> Start Test Output")[2]
        collection_blocked = patch_collection_failure(log, patch)
        info["patch_load_failure_evidence"] = collection_blocked
        stage = "collection error" if collection_blocked or re.search(r"(?m)^ERROR collecting |during collection|^_{2,} ERROR collecting", text) else "tests executed"
        info["module_load_error_observed"] = collection_blocked or bool(re.search(r"(?m)^E\s+(?:ImportError|SyntaxError|ModuleNotFoundError):", text))
        info["patch"]["applied"] = ">>>>> Applied Patch" in log.with_name("run_instance.log").read_text()
        info["official_log"] = str(log.relative_to(ROOT))
        status = parameter_statuses(log,parameters,status)
    else:
        info["patch"]["applied"] = None
    info.update(score_cases(targets, maintained, status))
    info.update(status="graded", test_execution=stage, declared_targets=calibration["declared_targets"])
    if calibration.get("extra_targets"):
        try:
            path = local_path(calibration["extra_baseline"])
            if patch:
                path = supplemental_prediction(episode, calibration, patch)
            observed = read_json(path)["statuses"]
            info["supplemental"] = {**score_cases(dict.fromkeys(calibration["extra_targets"], "FAILED"), [], observed),
                                    "evidence":str(path.relative_to(ROOT))}
        except (RuntimeError,ValueError,FileNotFoundError) as exc:
            info["supplemental"] = {"functional_grade":None,"status":"incomplete","reason":str(exc)}
    return info


def supplemental_prediction(episode, calibration, patch):
    identity = {"rubric_hash":calibration["rubric_hash"],"instance_id":calibration["instance_id"],
                "image":calibration["image"],"patch_hash":canonical_hash(patch)}
    for receipt in (ROOT/"results/development20_supplemental").glob("*/receipt.json"):
        saved = read_json(receipt)
        if saved["identity"] == identity:
            path = local_path(saved["evidence"])
            if sha256_file(path) != saved["evidence_sha256"]:
                raise ValueError("Supplemental evidence changed")
            return path
    with Run("development20_supplemental",identity) as run:
        path = control(run, episode.with_name("prepared.json"),"prediction",episode)
        write_json(run.path/"receipt.json", {"identity":identity,"evidence":str(path.relative_to(ROOT)),
                                             "evidence_sha256":sha256_file(path)})
        return path


def summarize(rows, manifest):
    summary = {}
    sizes = list(dict.fromkeys(row["size"] for row in rows))
    for name, ids in {"all20":manifest["instance_ids"], "anchors5":manifest["anchors"],
                      "new15":[k for k in manifest["instance_ids"] if k not in manifest["anchors"]]}.items():
        groups = {}
        for size in sizes:
            for condition in ("base","adapter"):
                group = {r["instance_id"]:r for r in rows if r["size"] == size and r["condition"] == condition
                         and r["status"] == "graded" and r["instance_id"] in ids}
                groups[size+" "+condition] = group
        cohort = {"expected_per_condition":len(ids), "groups":{}, "paired":{}}
        for label, group in groups.items():
            measures = {
                "generated_tokens":[r["tokens_generated"] for r in group.values()],
                "episode_seconds":[r["episode_seconds"] for r in group.values()],
                "decoded_tool_actions":[r["trace"]["decoded_tool_actions"] for r in group.values()],
                "malformed_tool_observations":[r["trace"]["malformed_tool_observations"] for r in group.values()],
                "confirmed_repository_editor_writes":[r["trace"]["confirmed_in_repo_editor_writes"] for r in group.values()],
                "first_confirmed_editor_write_turn":[r["trace"]["first_confirmed_editor_write_turn"] for r in group.values()],
                "regression_retention":[r["regression_pass_fraction"] for r in group.values()],
                "supplemental_grade":[r.get("supplemental",{}).get("functional_grade") for r in group.values()],
            }
            averages = {}
            for metric, values in measures.items():
                observed = [v for v in values if v is not None]
                averages[metric] = {"episodes":len(observed), "mean":statistics.mean(observed) if observed else None}
            cohort["groups"][label] = {"graded":len(group), "missing_ids":[k for k in ids if k not in group],
                "official_resolved":sum(r["official_resolved"] for r in group.values()),
                "nonempty":sum(r["patch"]["nonempty"] for r in group.values()),
                "episodes_with_test_runner_command":sum(bool(r["trace"]["observed_test_runner_commands"]) for r in group.values()),
                "episodes_with_reproduction_command":sum(bool(r["trace"]["observed_reproduction_commands"]) for r in group.values()),
                "episodes_with_package_edit":sum("package_source" in r["patch"]["files"].values() for r in group.values()),
                "episodes_editing_reference_package_file":sum(bool(r["patch"]["reference_package_overlap"]) for r in group.values()),
                "episodes_with_confirmed_submitted_source_edit":sum(r["traits"]["last_confirmed_submitted_source_edit_id"] is not None for r in group.values()),
                "episodes_checking_after_source_edit":sum(bool(r["traits"]["checks_after_last_confirmed_source_edit"]) for r in group.values()),
                "collection_errors":sum(r["test_execution"]=="collection error" for r in group.values()),
                "verified_budget_stops":sum(r["verified_token_limit"] for r in group.values()),
                "diagnostic_means":averages,
                "mean_observed_functional_grade":statistics.mean(r["functional_grade"] for r in group.values()) if group else None}
        contrasts = [(size+" base",size+" adapter") for size in sizes]
        for index,smaller in enumerate(sizes):
            contrasts.extend((smaller+" "+c,larger+" "+c) for larger in sizes[index+1:] for c in ("base","adapter"))
        for a,b in contrasts:
            pairs = [(groups[a][k],groups[b][k]) for k in ids if k in groups[a] and k in groups[b]]
            if any(x["base_image_id"] != y["base_image_id"] or x["runtime_image_id"] != y["runtime_image_id"]
                   for x,y in pairs):
                raise ValueError("Paired comparison has different task images")
            cohort["paired"][b+" minus "+a] = {field:paired_summary([(x[field],y[field]) for x,y in pairs],len(ids))
                                                for field in ("functional_grade","official_resolved")}
        summary[name] = cohort
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["calibrate","report"])
    parser.add_argument("--prepared")
    parser.add_argument("--baseline",help="Reuse a matching executed control")
    parser.add_argument("--tool-guide-v2",action="store_true",help="Report only new-protocol episodes, including anchors")
    args = parser.parse_args()
    setup_environment()
    with Run("development_partial_"+args.command,vars(args)) as run:
        if args.command == "calibrate":
            if not args.prepared:parser.error("--prepared required")
            info = calibrate(run, local_path(args.prepared),args.baseline)
            print(info["instance_id"], "calibrated targets:",len(info["targets"]))
            return
        manifest = read_json(MANIFEST)
        protocols = []
        sizes = dict(SIZES)
        if args.tool_guide_v2 and (ROOT/"results/partial_eval_tool_guide_v2_7b/protocol.json").exists():
            sizes["7B"] = "7b"
        for short in sizes.values():
            if args.tool_guide_v2:
                path = ROOT/f"results/partial_eval_tool_guide_v2_{short}/protocol.json"
                if path.exists():
                    protocol = read_json(path)
                    if (protocol.get("frozen_development20_ids") != manifest["instance_ids"] or
                            protocol.get("development20_manifest_sha256") != sha256_file(ROOT/MANIFEST)
                            or "worker_cleanup_sha256" not in protocol):
                        raise ValueError("Unexpected tool-guide panel protocol")
                    protocols.append({k:v for k,v in protocol.items() if k not in {"adapter","adapter_weights_sha256","model"}})
                continue
            original = read_json(f"results/benchmark_local_{short}_checkout_prompt_v1/protocol.json")
            new_path = ROOT/f"results/partial_eval_v1_{short}/protocol.json"
            if new_path.exists():
                expanded = read_json(new_path)
                if (expanded["development20_manifest_sha256"] != sha256_file(ROOT/MANIFEST)
                        or expanded["frozen_development20_ids"] != manifest["instance_ids"]
                        or original != {k:v for k,v in expanded.items() if k not in
                                        {"frozen_development20_ids","development20_manifest_sha256"}}):
                    raise ValueError("Anchor and expansion protocols do not match")
            protocols.append({k:v for k,v in original.items() if k not in {"adapter","adapter_weights_sha256","model"}})
        if not protocols or any(p != protocols[0] for p in protocols):
            raise ValueError("Model sizes used different agent protocols")
        cache = {}
        for path in sorted((ROOT/"results/development_partial_calibrate").glob("*/calibration.json")):
            c = read_json(path)
            if c["rubric_hash"] == rubric_identity():
                cache[c["instance_id"],c["image"],c["gold_control"]] = c
        rows = []
        for size,short in sizes.items():
            for key in manifest["instance_ids"]:
                folder = (ROOT/f"results/benchmark_local_{short}_checkout_prompt_v1/development"
                          if key in manifest["anchors"] else ROOT/f"results/partial_eval_v1_{short}/development20")
                if args.tool_guide_v2:
                    folder = ROOT/f"results/partial_eval_tool_guide_v2_{short}/development20"
                for condition in ("base","adapter"):
                    episode = folder/"tasks"/key/(condition+".json")
                    item = read_json(episode) if episode.exists() else {}
                    entry = {"instance_id":key,"condition":condition,"status":"incomplete","reason":item.get("error") or item.get("status","not run")}
                    if "grading_failure" in item:
                        failure = item["grading_failure"]
                        rejected = any(">>>>> Patch Apply Failed:" in p.read_text(errors="replace")
                                       for p in local_path(failure["run"]).rglob("run_instance.log"))
                        entry.update(reason=failure["error"],grader=failure["run"],official_resolved=None,
                                     patch_applied=False if rejected else None,
                                     demonstrated_repair=0 if rejected else None)
                    if item.get("status") == "graded":
                        prep = item["prepared_image_identity"]
                        calibration = cache.get((key,prep["base_image_id"],prep["gold_control"]))
                        if calibration:
                            try:
                                entry = grade_saved(run, episode, calibration)
                            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                                entry.update(reason=str(exc), official_resolved=item["resolved"],grader=item["grader"])
                        else:
                            entry["reason"] = "missing matched calibration"
                    rows.append({**entry,"size":size})
        summary = summarize(rows, manifest)
        write_json(run.path/"episodes.json", rows)
        write_json(run.path/"summary.json", {"rubric":RUBRIC, "rubric_hash":rubric_identity(),
                                             "inference_protocol":"tool-guide-v2" if args.tool_guide_v2 else "checkout-prompt-v1",
                                             "scoring_revision":"full-pytest-ids-v2",
                                             "parameter_evidence_sha256":sha256_file(ROOT/"src/swe_study/pytest_parameters.py"),
                                             "agent_traits_sha256":sha256_file(ROOT/"src/swe_study/agent_traits.py"),
                                             "reproduction_metric_sha256":sha256_file(ROOT/"src/swe_study/verification_commands.py"),
                                             "reporter_sha256":sha256_file(__file__),"cohorts":summary})
        print(json.dumps(summary["all20"]["groups"],indent=2))


if __name__ == "__main__":
    main()
