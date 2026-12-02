"""Development rubric v1. The official verdict is an independent measurement."""
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import PurePosixPath
import random
import re
import statistics


RUBRIC = "development-repair-v1"
EXTRA_TASK = "marshmallow-code__marshmallow-1359"


def supplemental_spec(spec):
    """The public issue explicitly names List and Tuple; test each independently."""
    if spec.instance_id != EXTRA_TASK:
        raise ValueError("No supplemental checks frozen for this task")
    filename = "test_study_container_datetime.py"
    cases = ["test_list", "test_tuple"]
    source = """from marshmallow import Schema, fields

def test_list():
    class Example(Schema):
        values = fields.List(fields.DateTime())
    assert Example().fields['values'].inner.format is not None

def test_tuple():
    class Example(Schema):
        values = fields.Tuple((fields.DateTime(),))
    assert Example().fields['values'].tuple_fields[0].format is not None
"""
    from swebench.harness.utils import record_test_exit_code
    lines = ["source /opt/miniconda3/bin/activate", "conda activate testbed || exit 1",
             "cd /testbed || exit 1", f"cat > {filename} <<'PY'", source, "PY",
             ": '>>>>> Start Test Output'", f"python -m pytest -rA {filename}", ": '>>>>> End Test Output'"]
    return replace(spec, eval_script_list=record_test_exit_code(lines),
                   FAIL_TO_PASS=[f"{filename}::{case}" for case in cases], PASS_TO_PASS=[])


def case_state(case, statuses):
    if case in statuses:
        return statuses[case]
    if statuses.get(case.split("::")[0]) == "ERROR":
        return "COLLECTION_ERROR"
    return "NOT_OBSERVED"


def calibrated_cases(task, baseline, gold):
    """Do not include baseline-passing tests or unrelated uncollected modules."""
    targets = {}
    for case in task["FAIL_TO_PASS"]:
        before = case_state(case, baseline)
        if before in {"FAILED", "ERROR", "COLLECTION_ERROR"} and case_state(case, gold) == "PASSED":
            targets[case] = before
    maintained = [case for case in dict.fromkeys(task["PASS_TO_PASS"])
                  if case_state(case, baseline) == case_state(case, gold) == "PASSED"]
    if not targets:
        raise ValueError(f"No calibrated target behaviors for {task['instance_id']}")
    return targets, maintained


def score_cases(targets, maintained, observed):
    families = defaultdict(list)
    cases = {}
    for case, before in targets.items():
        after = case_state(case, observed)
        families[case.partition("[")[0]].append(after == "PASSED")
        cases[case] = {"before":before, "after":after}
    if not families:
        raise ValueError("Missing calibrated targets")
    family_rates = {key: statistics.mean(values) for key, values in families.items()}
    retention = {case:case_state(case, observed) for case in maintained}
    return {"functional_grade":100 * statistics.mean(family_rates.values()),
            "target_count":len(targets), "target_passed":sum(v["after"] == "PASSED" for v in cases.values()),
            "family_pass_fractions":family_rates, "targets":cases,
            "regression_counts":dict(Counter(retention.values())), "regression_cases":retention,
            "regression_pass_fraction":sum(v == "PASSED" for v in retention.values()) / len(retention)
                                       if retention else None}


def patch_metrics(patch, repo):
    paths = re.findall(r"^diff --git .*? b/(.+)$", patch, re.M)
    package = repo.split("/")[1].split("-")[0]
    def kind(name):
        path = PurePosixPath(name)
        if any(p in {"test", "tests", "testing"} for p in path.parts) or path.name.startswith(("test_", "repro", "temp.")):
            return "test_or_reproduction"
        if path.suffix == ".py" and (path.parts[0] in {"src", package}):
            return "package_source"
        return "other"
    return {"nonempty":bool(patch), "characters":len(patch), "files":{p:kind(p) for p in paths}}


def trace_metrics(history):
    observations = {e["cause"]:e for e in history if "cause" in e and "observation" in e}
    root_match = re.search(r"<uploaded_files>\s*([^\n<]+)", history[0].get("message","")) if history else None
    root = PurePosixPath(root_match[1].strip()) if root_match else None
    valid = malformed = turns = edits = 0
    first_edit = None
    test_commands = []
    for e in history:
        if e.get("source") != "agent":
            continue
        if e.get("observation") == "error" and "cause" not in e:
            turns += 1
            malformed += int(bool(re.search(r"function|parameter|tool.call", e.get("content",""), re.I)))
        if "action" not in e:
            continue
        turns += 1
        meta = e.get("tool_call_metadata") or {}
        if not meta:
            continue
        valid += 1
        obs = observations.get(e["id"], {})
        cmd = e.get("args", {}).get("command", "")
        if obs.get("observation") == "run" and re.search(r"(?:^|[;&|]\s*|\s-m\s+)(?:pytest|py\.test|unittest)\b", cmd):
            test_commands.append({"command":cmd, "exit_code":obs.get("extras",{}).get("exit_code")})
        if meta.get("function_name") != "str_replace_editor":
            continue
        calls = meta["model_response"]["choices"][0]["message"].get("tool_calls") or []
        for call in calls:
            if call.get("id") != meta["tool_call_id"]:
                continue
            args = json.loads(call["function"]["arguments"])
            path = PurePosixPath(args.get("path",""))
            content = obs.get("content","")
            if (root and args.get("command") in {"create","insert","str_replace"} and ".." not in path.parts
                    and (path.is_relative_to(root) or path.is_relative_to("/testbed"))
                    and ("has been edited." in content or content.startswith("File created successfully at:"))):
                edits += 1
                if first_edit is None:
                    first_edit = turns
    return {"observed_agent_turns":turns, "decoded_tool_actions":valid, "malformed_tool_observations":malformed,
            "confirmed_in_repo_editor_writes":edits, "first_confirmed_editor_write_turn":first_edit,
            "observed_test_runner_commands":test_commands}


def paired_summary(pairs, expected):
    deltas = [b - a for a, b in pairs]
    out = {"paired_tasks":len(deltas), "expected_tasks":expected, "complete":len(deltas) == expected}
    if deltas:
        rng = random.Random(6158)
        boot = sorted(statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
        out.update(mean_delta=statistics.mean(deltas), wins=sum(d > 0 for d in deltas),
                   ties=deltas.count(0), losses=sum(d < 0 for d in deltas),
                   paired_task_bootstrap_95=[boot[49], boot[1949]])
    return out
