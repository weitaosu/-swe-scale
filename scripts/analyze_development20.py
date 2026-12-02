#!/usr/bin/env python3
"""Join replayed grades, observed agent behavior and real model-server measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from swe_study.audit import Run
from swe_study.common import local_path, read_json, read_jsonl, setup_environment, write_json

SIZES = {"1.5B":"15b","3B":"3b","7B":"7b"}


def missing_content_actions(rows):
    """Index rejected creates by the saved API response to check the original model text."""
    actions = defaultdict(list)
    for row in rows:
        rejected = {e["action_id"]: e for e in row["traits"]["editor_events"] if e["outcome"] == "missing_file_text"}
        if not rejected:
            continue
        trajectory, = local_path(row["agent_run"]).rglob("output.jsonl")
        output, = (v for _,v in read_jsonl(trajectory))
        events = {e["id"]: e for e in output["history"] if "id" in e}
        for action_id, edit in rejected.items():
            meta = events[action_id]["tool_call_metadata"]
            response = meta["model_response"]
            call, = (c for c in response["choices"][0]["message"]["tool_calls"] if c["id"] == meta["tool_call_id"])
            args = json.loads(call["function"]["arguments"])
            if args.get("command") != "create" or args.get("file_text") is not None:
                raise ValueError(f"Rejection does not match decoded arguments: {trajectory}, action {action_id}")
            key = row["size"], row["condition"], row["instance_id"], response["id"]
            actions[key].append({"size":key[0], "condition":key[1], "instance_id":key[2], "response_id":key[3],
                                 "trajectory":str(trajectory.relative_to(ROOT)), "action_id":action_id,
                                 "observation_id":edit["observation_id"], "decoded_keys":sorted(args)})
    return actions


def measured_generation(rejected):
    folders = {ROOT/f"results/partial_eval_tool_guide_v2_{short}/development20":size for size,short in SIZES.items()}
    stats = defaultdict(Counter)
    sources = defaultdict(set)
    for meta_file in sorted((ROOT/"results/development20_server").glob("*/run.json")):
        meta = read_json(meta_file)
        size = folders.get(Path(meta["config"]["folder"]))
        if size is None:
            continue
        if meta["status"]!="passed":
            raise ValueError("Incomplete serving evidence: "+str(meta_file))
        events = meta_file.parent/"events.jsonl"
        for line,e in read_jsonl(events):
            if e["event"]!="completion":
                continue
            key = (size,e["condition"],e["task_id"])
            group = stats[key]
            sources[key].add(str(events.relative_to(ROOT)))
            group["model_calls"] += 1
            group["model_seconds"] += e["seconds"]
            group["generated_tokens"] += e["response"]["usage"]["completion_tokens"]
            group["peak_reserved_bytes"] = max(group["peak_reserved_bytes"],e["peak_reserved_bytes"])
            for record in rejected.get((*key, e["response"]["id"]), ()):
                if "server_log" in record:
                    raise ValueError("Duplicate original response for a rejected create: "+record["response_id"])
                raw = e["raw_output"]
                record.update(server_log=str(events.relative_to(ROOT)), line=line+1,
                              mentions_file_text="file_text" in raw, named_xml_tag="<parameter=file_text>" in raw,
                              named_json_key=bool(re.search(r'"file_text"\s*:',raw)))
    if any("server_log" not in item for items in rejected.values() for item in items):
        raise ValueError("Missing original API response for a rejected create")
    return {key:{**counts, "server_logs":"; ".join(sorted(sources[key]))} for key,counts in stats.items()}


def episode_record(row, replay, generation, cohort):
    key = row["instance_id"]
    if (row["status"]!="graded" or replay["differences"] or row["functional_grade"]!=replay["functional_grade"]
            or row["official_resolved"]!=replay["official_resolved"] or row["targets"]!=replay["targets"]
            or row["regression_cases"]!=replay["regression_cases"]):
        raise ValueError("Replay and reported evidence disagree: "+key)
    if generation["model_calls"]==0 or generation["generated_tokens"]!=row["tokens_generated"]:
        raise ValueError("Model completions disagree with the frozen token ledger: "+key)
    traits = row["traits"]
    source = sum(kind=="package_source" for kind in row["patch"]["files"].values())
    verified = traits["checks_after_last_confirmed_source_edit"]
    stop = row["stop"]
    if stop == "Agent got stuck in a loop":
        stop = "loop"
    elif stop and stop.startswith("Agent reached maximum iteration"):
        stop = "turn limit"
    elif row["verified_token_limit"]:
        stop = "token limit"
    else:
        stop = stop or "no agent error"
    transitions = row["targets"].values()
    target_outcomes = Counter(t["after"] for t in transitions)
    reg = row["regression_counts"]
    checks = traits["verification_commands"]
    earlier = row["calibrated_before_id_expansion"]
    writes = [e for e in traits["editor_events"] if e["outcome"]=="written"]
    repo_writes = sum(e["repo_path"] is not None for e in writes)
    if repo_writes != row["trace"]["confirmed_in_repo_editor_writes"]:
        raise ValueError("Confirmed write counts disagree: "+key)
    return {"size":row["size"],"condition":row["condition"],"instance_id":key,"cohort":cohort,
            "official_resolved":row["official_resolved"],"repair_score":row["functional_grade"],
            "targets_passed":row["target_passed"],"targets_calibrated":row["target_count"],
            "named_target_families":len(row["family_pass_fractions"]),
            "prior_target_count":earlier["targets"], "prior_regression_count":earlier["regression_checks"],
            "target_outcomes":json.dumps(target_outcomes, sort_keys=True),
            "collection_to_executed_failure":sum(t["before"]=="COLLECTION_ERROR" and t["after"]=="FAILED" for t in transitions),
            "regression_checks":len(row["regression_cases"]),"regression_pass":reg.get("PASSED",0),
            "regression_fail":reg.get("FAILED",0),"regression_not_observed":reg.get("NOT_OBSERVED",0),
            "regression_other":sum(v for k,v in reg.items() if k not in {"PASSED","FAILED","NOT_OBSERVED"}),
            "nonempty_patch":row["patch"]["nonempty"],"package_source_patch":bool(source),
            "reference_source_overlap":bool(row["patch"]["reference_package_overlap"]),
            "patch_files":json.dumps(row["patch"]["files"], sort_keys=True),
            "patch_applied":row["patch"]["applied"], "patch_sha256":replay["patch_sha256"],
            "patch_load_failure_evidence":row.get("patch_load_failure_evidence"),
            "test_execution":row["test_execution"],"supplemental_score":row.get("supplemental",{}).get("functional_grade"),
            "decoded_tools":row["trace"]["decoded_tool_actions"],"malformed_tools":row["trace"]["malformed_tool_observations"],
            "plain_messages":traits["plain_assistant_messages"],"editor_rejections":traits["editor_rejections"],
            "create_missing_file_text":traits["editor_outcomes"].get("missing_file_text",0),
            "editor_outcomes":json.dumps(traits["editor_outcomes"], sort_keys=True),
            "editor_writes":len(writes), "confirmed_repo_writes":repo_writes,
            "undo_confirmed":traits["editor_outcomes"].get("undone",0),
            "named_repros":sum(c["kind"]=="named_reproduction" for c in checks),
            "project_cli_checks":sum(c["kind"]=="project_cli" for c in checks),
            "other_python_scripts":len(traits["other_python_scripts"]),
            "suite_commands":sum(c["kind"]=="test_runner" for c in checks),
            "source_edit_observed":verified is not None,
            "checked_after_source_edit":bool(verified) if verified is not None else None,
            "exit_zero_after_source_edit":any(c["exit_code"]==0 for c in verified) if verified is not None else None,
            **generation,"episode_seconds":row["episode_seconds"],"stop":stop,
            "agent_run":str(local_path(row["agent_run"]).relative_to(ROOT)),
            "original_grader":str(local_path(row["grader"]).relative_to(ROOT)),
            "untouched_control":row["calibration"], "gold_log":row["gold_log"], "replay_evidence":replay["evidence"]}


def aggregate(group):
    fields = ("nonempty_patch","package_source_patch","reference_source_overlap","collection_to_executed_failure",
              "regression_pass","regression_fail","regression_not_observed","regression_other","plain_messages",
              "editor_rejections","create_missing_file_text","editor_writes","confirmed_repo_writes","undo_confirmed",
              "malformed_tools","decoded_tools","suite_commands","named_repros","project_cli_checks",
              "other_python_scripts","source_edit_observed")
    result = {k:sum(r[k] for r in group) for k in fields}
    result.update(episodes=len(group),resolved=sum(r["official_resolved"] for r in group),
                  mean_grade=mean(r["repair_score"] for r in group),stops=dict(Counter(r["stop"] for r in group)),
                  checks_after=sum(r["checked_after_source_edit"] is True for r in group),
                  exit_zero_after=sum(r["exit_zero_after_source_edit"] is True for r in group),
                  collection_errors=sum(r["test_execution"]=="collection error" for r in group),
                  attributed_load_failures=sum(r["patch_load_failure_evidence"] is True for r in group),
                  episodes_running_repros=sum(r["named_repros"]>0 for r in group),
                  peak_reserved_gib=max(r["peak_reserved_bytes"] for r in group)/2**30)
    for field in ("generated_tokens","model_calls","model_seconds","episode_seconds"):
        result["mean_"+field] = mean(r[field] for r in group)
    return result


def table(headers, lines):
    return ["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
            *["| "+" | ".join(map(str,line))+" |" for line in lines],""]


def markdown(run, report, replay, groups, records, original_summary, rejected):
    def link(path):
        return Path(os.path.relpath(local_path(path),run.path)).as_posix()
    scores = Counter(r["repair_score"] for r in records)
    panel = [r for r in records if (r["size"],r["condition"])==("1.5B","base")]
    cases = sum(r["targets_calibrated"] for r in panel)
    regressions = sum(r["regression_checks"] for r in panel)
    validation = read_json(replay/"validation.json")
    logs = validation["raw_case_logs_checked"]
    lines = ["# Results: 20 matched issues, three model sizes, base and LoRA","",
             f"**{sum(r['official_resolved'] for r in records)} of {len(records)} real attempts resolved their issue.** "
             f"{scores[100]} earned 100/100, {scores[0]} earned zero and {sum(n for s,n in scores.items() if 0<s<100)} "
             "earned partial repair credit. A task's grade is the percentage of calibrated target behaviors fixed, "
             "with equal weight per named test and equal weight per parameter within that test.","",
             "[120 individual grades and metrics](episodes.csv) · [Case and event evidence]("
             +link(report/"episodes.json")+") · [Official replay]("+link(replay/"validation.json")+")","",
             f"The pinned grader ran {validation['patches_executed']} saved patches in Docker. For the "
             f"{len(records)-validation['patches_executed']} empty predictions it returned unresolved; their case outcomes "
             "come from executed untouched controls. A second check matched full case IDs, statuses and module collection "
             f"errors against [{logs['untouched']} untouched, {logs['gold']} gold and {logs['prediction']} patched logs]("
             +link(replay/"raw_case_audit.json")+"). No model outputs were regenerated.","",
             f"Resolving whitespace-truncated pytest IDs changed the target count from {sum(r['prior_target_count'] for r in panel)} "
             f"to **{cases}** across {sum(r['named_target_families'] for r in panel)} named tests, and the count of designated "
             f"regression cases from {sum(r['prior_regression_count'] for r in panel):,} to **{regressions:,}** per condition. "
             "Both counts use the same 20 tasks. Only targets that failed or were collection-blocked before the gold fix qualify.",""]
    lines += table(["Condition","Resolved /20","Repair /100","Patches","Package edits","Touched reference package file",
                    "Loops","Turn limit","No agent error"],
                   ([k,f"{g['resolved']}/20",f"{g['mean_grade']:.1f}",g["nonempty_patch"],g["package_source_patch"],
                     g["reference_source_overlap"],g["stops"].get("loop",0),g["stops"].get("turn limit",0),
                     g["stops"].get("no agent error",0)] for k,g in groups.items()))
    lines += ["Package edits are unique episodes, classified by path. Reference-file overlap is a post-inference "
              "diagnostic. [What the successful and unsuccessful patches did on the same issues]("
              +link(ROOT/"docs/development20.md")+"#what-the-paired-runs-showed).","","## Tool use and verification","",
              f"The same zero grade hides different behavior. The 3B base produced {groups['3B base']['plain_messages']} "
              f"plain assistant messages. The 1.5B and 7B bases made {groups['1.5B base']['create_missing_file_text']} and "
              f"{groups['7B base']['create_missing_file_text']} `create` calls with no decoded file content. Of "
              f"[{len(rejected)} rejected creates traced to the original server text](rejected_creates.json), "
              f"{sum(r['mentions_file_text'] for r in rejected)} mentioned `file_text`, and "
              f"{sum(r['named_xml_tag'] or r['named_json_key'] for r in rejected)} contained the named XML argument or JSON key.",""]
    lines += table(["Condition","Decoded calls","Malformed tool observations","Rejected editor calls","Plain messages",
                    "Repo / all confirmed editor writes",
                    "Named script invocations (episodes)","Project CLI invocations","Suite commands",
                    "Checked after source edit / observable","Exit zero after edit"],
                   ([k,g["decoded_tools"],g["malformed_tools"],g["editor_rejections"],g["plain_messages"],
                     f"{g['confirmed_repo_writes']}/{g['editor_writes']}" if g["editor_writes"] else "0/0",
                     f"{g['named_repros']} ({g['episodes_running_repros']})",g["project_cli_checks"],g["suite_commands"],
                     f"{g['checks_after']}/{g['source_edit_observed']}" if g["source_edit_observed"] else "N/A",
                     g["exit_zero_after"] if g["source_edit_observed"] else "N/A"] for k,g in groups.items()))
    lines += ["A check is an observed command, not a statement of intent: a named reproduction, pytest/unittest "
              "runner, or direct project CLI (`sqlfluff lint`). Timing is relative to the last confirmed editor "
              "change to a package file present in the submitted patch. Shell writes are not inferred. Exit zero "
              "is the shell command's status. Other direct Python scripts, including fixture creation, are recorded separately.","",
              f"Of {sum(g['source_edit_observed'] for g in groups.values())} attempts with a confirmed edit to submitted "
              f"package source, {sum(g['checks_after'] for g in groups.values())} ran a recognized check afterward. "
              f"{sum(g['exit_zero_after'] for g in groups.values())} had a zero exit code; "
              f"{sum(r['exit_zero_after_source_edit'] is True and r['official_resolved'] for r in records)} of those "
              "passed the official repair tests.","",
              "## Cost and effects on existing behavior",""]
    lines += table(["Condition","Mean tokens","Mean model calls","Mean generation s","Mean episode s",
                    "Peak reserved GiB","Pass / fail / not observed (regression cases)","Collection errors (patch-attributable load errors)"],
                   ([k,round(g["mean_generated_tokens"]),f"{g['mean_model_calls']:.1f}",f"{g['mean_model_seconds']:.1f}",
                     f"{g['mean_episode_seconds']:.1f}",f"{g['peak_reserved_gib']:.2f}",
                     f"{g['regression_pass']} / {g['regression_fail']} / {g['regression_not_observed']}",
                     f"{g['collection_errors']} ({g['attributed_load_failures']})"] for k,g in groups.items()))
    lines += [f"Generation seconds and peak PyTorch reserved memory come from {sum(r['model_calls'] for r in records):,} "
              "actual GPU completions. Episode "
              "wall time includes tools and runtime startup. Case totals weight parameter variants individually "
              "for this diagnostic only. An empty patch inherits the executed untouched checkout; unobserved "
              "checks are not recorded as failures. Collection errors can persist from the baseline.","",
              "## Repairs, regressions and collection",""]
    for r in records:
        name = f"{r['size']} {r['condition']}, {r['instance_id']}"
        if (r["official_resolved"] or r["regression_fail"] or r["regression_not_observed"] or
                r["patch_load_failure_evidence"] or r["collection_to_executed_failure"]):
            details = []
            if r["official_resolved"]:
                details.append(f"officially resolved; {r['targets_passed']}/{r['targets_calibrated']} targets and "
                               f"{r['regression_pass']}/{r['regression_checks']} regression checks passed")
            if r["regression_fail"]:
                noun = "case" if r["regression_fail"] == 1 else "cases"
                details.append(f"{r['regression_fail']} previously passing {noun} failed")
            if r["regression_not_observed"]:
                details.append(f"{r['regression_not_observed']} previously passing cases not observed")
            if r["collection_to_executed_failure"]:
                details.append(f"{r['collection_to_executed_failure']} previously collection-blocked targets ran but failed")
            if r["patch_load_failure_evidence"]:
                details.append("the test process reported a load error attributable to the patch")
            lines.append(f"- **{name}:** "+ "; ".join(details)+". [Test output]("+link(r["replay_evidence"])+
                         ") · [Patch]("+link(local_path(r["original_grader"])/"predictions.jsonl")+")")
    lines += ["","## Five anchors and fifteen additions",""]
    cohort_rows = original_summary["cohorts"]
    def cohort_cells(cohort, label):
        g = cohort_rows[cohort]["groups"][label]
        return [f"{g['official_resolved']}/{g['graded']}",g["nonempty"],f"{g['mean_observed_functional_grade']:.2f}"]
    lines += table(["Condition","Anchors: resolved","Patches","Mean grade","Additions: resolved","Patches","Mean grade"],
                   ([k,*cohort_cells("anchors5",k),*cohort_cells("new15",k)] for k in groups))
    lines += ["## All 20 tasks side by side","",
              "Each cell gives the repair grade /100 and what was submitted: empty, package source, or other files only.",""]
    by_task = defaultdict(dict)
    for r in records:
        kind = "empty"
        if r["nonempty_patch"]:
            kind = "source" if r["package_source_patch"] else "other"
        by_task[r["instance_id"]][r["size"]+" "+r["condition"]] = f"{r['repair_score']:g} · {kind}"
    lines += table(["Issue", *groups], ([task, *(cells[k] for k in groups)] for task,cells in by_task.items()))
    lines += ["## Paired comparisons",""]
    for key,value in original_summary["cohorts"]["all20"]["paired"].items():
        p = value["functional_grade"]
        lines.append(f"- {key}: win/tie/loss {p['wins']}/{p['ties']}/{p['losses']}; "
                     f"mean grade difference {p['mean_delta']:+g} points (descriptive paired bootstrap 95% interval "
                     f"{p['paired_task_bootstrap_95']}).")
    lines += ["","[All cohort contrasts, completeness checks and diagnostic averages]("+link(report/"summary.json")+
              "). There is one trajectory per task and condition. The intervals resample paired development "
              "tasks; they do not measure run-to-run variability or establish a ranking on the untouched final suite."]
    (run.path/"analysis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",required=True)
    parser.add_argument("--replay",required=True)
    args = parser.parse_args()
    setup_environment()
    report, replay = local_path(args.report),local_path(args.replay)
    validation = read_json(replay/"validation.json")
    if (local_path(validation["source_report"])!=report or validation["episodes"]!=120 or validation["changed_episodes"]
            or read_json(replay/"run.json")["status"]!="passed" or
            validation.get("raw_case_logs_checked")!={"untouched":20,"gold":20,"prediction":validation["patches_executed"]}):
        raise ValueError("Expected a successful full-ID official replay of this exact report, including its raw case audit")
    rows = read_json(report/"episodes.json")
    summary = read_json(report/"summary.json")
    grade_rows = read_json(replay/"episodes.json")
    def key(r):
        return r["size"],r["condition"],r["instance_id"]
    grades = {key(r):r for r in grade_rows}
    manifest = read_json("manifests/development20_v1.json")
    expected = {(s,c,i) for s in SIZES for c in ("base","adapter") for i in manifest["instance_ids"]}
    with Run("development20_run_analysis",vars(args)) as run:
        rejected = missing_content_actions(rows)
        generation = measured_generation(rejected)
        if (len(rows)!=len(grade_rows) or len(rows)!=120 or {key(r) for r in rows}!=expected
                or set(grades)!=expected or set(generation)!=expected):
            raise ValueError("Episode, grader and server denominators differ")
        results = [episode_record(r, grades[key(r)], generation[key(r)],
                                  "anchors5" if r["instance_id"] in manifest["anchors"] else "new15") for r in rows]
        with (run.path/"episodes.csv").open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        groups = {size+" "+c:aggregate([r for r in results if r["size"]==size and r["condition"]==c])
                  for size in SIZES for c in ("base","adapter")}
        rejections = [r for items in rejected.values() for r in items]
        write_json(run.path/"rejected_creates.json", rejections)
        write_json(run.path/"summary.json",{"source_report":str(report.relative_to(ROOT)),
                   "official_replay":str(replay.relative_to(ROOT)), "groups":groups,"cohorts":summary["cohorts"]})
        markdown(run,report,replay,groups,results,summary,rejections)
        print(run.path/"analysis.md")


if __name__=="__main__":
    main()
