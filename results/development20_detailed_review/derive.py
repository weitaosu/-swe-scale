"""Descriptive cross-tabs of the audited development panel. Run from the project root."""
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from swe_study.audit import Run
from swe_study.common import local_path, read_json, read_jsonl, sha256_file, write_json
from swe_study.partial_grading import patch_metrics

SOURCE = local_path("results/development20_run_analysis/20261202T051103-d6fd1aa5")
VALIDATION = local_path("results/development20_analysis_verification/20261202T052853-655e1cab/validation.json")
SIZES = ("1.5B", "3B", "7B")


def index(rows):
    by_key = {(r["size"], r["condition"], r["instance_id"]): r for r in rows}
    assert len(by_key) == len(rows)
    return by_key


def episode(row, r, replay, gold):
    task = row["instance_id"]
    assert r["status"] == "graded" and not replay["differences"]
    assert r["targets"] == replay["targets"] and r["regression_cases"] == replay["regression_cases"]
    assert r["functional_grade"] == replay["functional_grade"] == float(row["repair_score"])
    assert r["official_resolved"] == replay["official_resolved"] == (row["official_resolved"] == "True")
    pred, = (entry for _, entry in read_jsonl(local_path(row["original_grader"]) / "predictions.jsonl"))
    assert pred["instance_id"] == task
    assert hashlib.sha256(pred["model_patch"].encode()).hexdigest() == row["patch_sha256"] == replay["patch_sha256"]

    repo, reference, existing, control = gold
    assert control == r["gold_control"]
    source = {p for p, kind in r["patch"]["files"].items() if kind == "package_source"}
    assert source & reference == set(r["patch"]["reference_package_overlap"])
    traits = r["traits"]
    edited, views, source_ids = set(), {}, []
    for event in sorted(traits["editor_events"], key=lambda e: e["action_id"]):
        path = event["repo_path"]
        if event["outcome"] == "viewed" and path in existing and path not in edited:
            views.setdefault(path, event["action_id"])
        if event["outcome"] in ("written", "undone"):
            edited.add(path)
            if path in source:
                source_ids.append(event["action_id"])
    assert bool(source_ids) == bool(source)
    before, after = [], []
    if source_ids:
        before = [c for c in traits["verification_commands"] if c["action_id"] < source_ids[0]]
        after = [c for c in traits["verification_commands"] if c["action_id"] > source_ids[-1]]
    assert (after if source_ids else None) == traits["checks_after_last_confirmed_source_edit"]
    repeated = {c["command"] for c in before} & {c["command"] for c in after}
    flips = [(a["action_id"], b["action_id"]) for a in before for b in after
             if a["command"] == b["command"] and a["exit_code"] not in (None, 0) and b["exit_code"] == 0]

    if r["official_resolved"]:
        assert source
        stage = "source; resolved"
    elif source:
        stage = "source; unresolved"
    elif r["patch"]["nonempty"]:
        stage = "other files only"
    else:
        stage = "empty"
    return {
        "size": r["size"], "condition": r["condition"], "instance_id": task, "repo": repo, "cohort": row["cohort"],
        "stage": stage, "stop": row["stop"], "score": r["functional_grade"], "resolved": r["official_resolved"],
        "nonempty": r["patch"]["nonempty"], "source": bool(source), "source_paths": sorted(source),
        "reference_overlap": sorted(source & reference), "eligible_reference_paths": sorted(existing),
        "root_viewed": any(e["outcome"] == "viewed" and e["repo_path"] == "." for e in traits["editor_events"]),
        "reference_views_before_same_file_edit": views, "source_edit_ids": source_ids,
        "checks_before_first": before, "checks_after_last": after, "commands_on_both_sides": sorted(repeated),
        "nonzero_to_zero_action_ids": flips, "families": len(r["family_pass_fractions"]), "target_count": r["target_count"],
        "regression_count": len(r["regression_cases"]), "regression_outcomes": r["regression_counts"],
        "target_transitions": dict(Counter(t["before"] + " -> " + t["after"] for t in r["targets"].values())),
        "tokens": int(row["generated_tokens"]), "model_calls": int(row["model_calls"]), "seconds": float(row["episode_seconds"]),
        "verified_task_budget_stop": r["verified_token_limit"], "agent_run": row["agent_run"],
        "original_grader": row["original_grader"], "replay_evidence": row["replay_evidence"],
    }


def counts(rows):
    return {
        "episodes": len(rows), "patches": sum(r["nonempty"] for r in rows), "source_edits": sum(r["source"] for r in rows),
        "reference_overlap": sum(bool(r["reference_overlap"]) for r in rows), "resolved": sum(r["resolved"] for r in rows),
        "tasks": len({r["instance_id"] for r in rows}),
        "tasks_with_source_edits": len({r["instance_id"] for r in rows if r["source"]}),
    }


def statistics(rows):
    stops = defaultdict(Counter)
    for r in rows:
        stops[r["stop"]][r["stage"]] += 1
    return {
        **counts(rows), "stages": dict(Counter(r["stage"] for r in rows)), "stages_by_stop": stops,
        "root_viewed": sum(r["root_viewed"] for r in rows),
        "eligible_for_ref_view": sum(bool(r["eligible_reference_paths"]) for r in rows),
        "ref_view_before_same_file_edit": sum(bool(r["reference_views_before_same_file_edit"]) for r in rows),
        "checks_before": sum(bool(r["checks_before_first"]) for r in rows),
        "checks_after": sum(bool(r["checks_after_last"]) for r in rows),
        "checks_both_sides": sum(bool(r["checks_before_first"] and r["checks_after_last"]) for r in rows),
        "same_command_both_sides": sum(bool(r["commands_on_both_sides"]) for r in rows),
        "same_command_nonzero_to_zero": sum(bool(r["nonzero_to_zero_action_ids"]) for r in rows),
        "zero_after": sum(any(v["exit_code"] == 0 for v in r["checks_after_last"]) for r in rows),
        "model_calls": sum(r["model_calls"] for r in rows), "seconds": sum(r["seconds"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows), "median_tokens": median(r["tokens"] for r in rows),
        "max_tokens": max(r["tokens"] for r in rows),
        "tokens_without_submitted_source": sum(r["tokens"] for r in rows if not r["source"]),
        "verified_task_budget_stops": sum(r["verified_task_budget_stop"] for r in rows),
    }


def main():
    config = {"source": str(SOURCE.relative_to(ROOT)), "source_verification": str(VALIDATION.relative_to(ROOT)),
              "analysis_sha256": sha256_file(__file__)}
    with Run("development20_detailed_review", config) as run:
        summary = read_json(SOURCE / "summary.json")
        verified = read_json(VALIDATION)
        for name, digest in verified["sha256"].items():
            assert sha256_file(SOURCE / name) == digest, name
        raw = local_path(summary["source_report"])
        replay = local_path(summary["official_replay"])
        validation = read_json(replay / "validation.json")
        assert validation["changed_episodes"] == 0
        assert validation["raw_case_logs_checked"] == {"untouched": 20, "gold": 20, "prediction": 29}
        ids = read_json("manifests/development20_v1.json")["instance_ids"]
        with (SOURCE / "episodes.csv").open() as f:
            table = index(list(csv.DictReader(f)))
        graded, official = index(read_json(raw / "episodes.json")), index(read_json(replay / "episodes.json"))
        assert set(table) == set(graded) == set(official) == {(s,c,i) for s in SIZES for c in ("base","adapter") for i in ids}
        protocols = [read_json(f"results/partial_eval_tool_guide_v2_{s}/protocol.json")["agent_config"]
                     for s in ("15b", "3b", "7b")]
        assert protocols.count(protocols[0]) == 3
        gold = {}
        for task in ids:
            control = graded["1.5B", "base", task]["gold_control"]
            reference, = read_json(local_path(control) / "grading_dataset_enriched.json")
            repo = reference["repo"]
            paths = patch_metrics(reference["patch"], repo)["files"]
            source = {p for p, kind in paths.items() if kind == "package_source"}
            existing = source.intersection(re.findall(r"^--- a/(.+)$", reference["patch"], re.M))
            gold[task] = repo, source, existing, control

        rows = [episode(r, graded[k], official[k], gold[k[2]]) for k, r in table.items()]
        groups = {f"{s} {c}": statistics([r for r in rows if (r["size"], r["condition"]) == (s, c)])
                  for s in SIZES for c in ("base", "adapter")}
        for name, g in groups.items():
            old = summary["groups"][name]
            assert (g["source_edits"], g["reference_overlap"], g["resolved"], g["checks_after"], g["zero_after"]) == (
                old["package_source_patch"], old["reference_source_overlap"], old["resolved"], old["checks_after"], old["exit_zero_after"])
        adapters = [r for r in rows if r["condition"] == "adapter"]
        paired, coverage = {}, {}
        for field in ("nonempty", "source", "reference_overlap", "resolved"):
            have = {s: {r["instance_id"] for r in adapters if r["size"] == s and r[field]} for s in SIZES}
            three, seven = have["3B"], have["7B"]
            paired[field] = {"3B_only": sorted(three-seven), "7B_only": sorted(seven-three),
                             "both": sorted(three & seven), "neither": sorted(set(ids)-(three | seven))}
            coverage[field] = sorted(set.union(*have.values()))
        metrics = {
            "source": config["source"], "verified_sha256": verified["sha256"], "agent_config": protocols[0],
            "conditions": groups, "all": statistics(rows), "all_adapters": statistics(adapters),
            "distinct_issues_across_adapters": coverage, "paired_3B_7B_adapters": paired,
            "adapters_by_repo": {repo: counts([r for r in adapters if r["repo"] == repo]) for repo in sorted({r["repo"] for r in rows})},
            "by_target_families": {name: counts([r for r in rows if (r["families"] == 1) == single])
                                   for name, single in [("one", True), ("multiple", False)]},
        }
        write_json(run.path / "derived_metrics.json", metrics)
        write_json(run.path / "per_attempt_evidence.json", rows)
        print("Matched", len(rows), "grades and patch hashes; task stages:", metrics["all"]["stages"])
        print("Issues reached:", {field: len(issues) for field, issues in coverage.items()})
        print(run.path / "derived_metrics.json")


if __name__ == "__main__":
    main()
