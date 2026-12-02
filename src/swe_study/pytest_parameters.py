"""Disambiguate whitespace-truncated pytest IDs using executed control logs."""
from collections import defaultdict
from functools import lru_cache
import re

from .common import local_path, read_json
from .partial_grading import case_state


def summary_lines(path):
    text = local_path(path).read_text(errors="replace")
    _, start, text = text.partition(">>>>> Start Test Output")
    text, end, _ = text.partition(">>>>> End Test Output")
    if not start or not end:
        raise ValueError(f"No complete test output section in {path}")
    return re.findall(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) ([^\r\n]+::[^\r\n]+)$",text,re.M)


def parameter_statuses(log, groups, statuses):
    """A failure reason may follow the full ID. Never infer a variant from a prefix alone."""
    if not groups:
        return statuses
    exact = {}
    for state, line in summary_lines(log):
        names = groups.get(line.split(maxsplit=1)[0], ())
        # Strip reason suffixes from the right: " - " can occur inside an ID.
        name = line
        while names and name not in names and " - " in name:
            name = name.rpartition(" - ")[0]
        if name in names:
            if name in exact and exact[name] != state:
                raise ValueError(f"Conflicting pytest results for {name} in {log}")
            exact[name] = state
    return {**{k:v for k,v in statuses.items() if k not in groups}, **exact}


@lru_cache(maxsize=128)
def parameter_controls(gold_control, gold_log, baseline):
    row, = read_json(local_path(gold_control)/"grading_dataset_enriched.json")
    declared = set(row["FAIL_TO_PASS"]) | set(row["PASS_TO_PASS"])
    groups = defaultdict(set)
    for status, line in summary_lines(gold_log):
        token = line.split(maxsplit=1)[0]
        if status == "PASSED" and "[" in token and token in declared and line.endswith("]"):
            groups[token].add(line)
    groups = {short:sorted(names) for short,names in groups.items() if names != {short}}
    before = read_json(baseline)
    return row, groups, parameter_statuses(before["log"],groups,before["statuses"])


def calibrated_parameters(calibration):
    row, groups, before = parameter_controls(calibration["gold_control"],calibration["gold_log"],
                                             calibration["baseline"])
    targets = {k:v for k,v in calibration["targets"].items() if k not in groups}
    retained = [k for k in calibration["maintained"] if k not in groups]
    for short in row["FAIL_TO_PASS"]:
        for name in groups.get(short,()):
            status = case_state(name,before)
            if status in {"FAILED","ERROR","COLLECTION_ERROR"}:
                targets[name] = status
    for short in row["PASS_TO_PASS"]:
        retained.extend(name for name in groups.get(short,()) if case_state(name,before)=="PASSED")
    if not targets:
        raise ValueError("No individually calibrated target cases for "+row["instance_id"])
    return targets, list(dict.fromkeys(retained)), before, groups
