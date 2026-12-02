import json
import importlib.util
from types import SimpleNamespace

import pytest

from swe_study.benchmark import suite_rows
from swe_study.common import ROOT, read_json
from swe_study.data import normalize_text, records
from swe_study.partial_grading import calibrated_cases, paired_summary, score_cases, trace_metrics
from swe_study.verification_commands import reproduction_commands
from swe_study.agent_traits import observed_traits
from swe_study.pytest_parameters import calibrated_parameters, parameter_statuses


def test_empty_single_family_partial_and_full_with_regression():
    task = {"instance_id":"example", "FAIL_TO_PASS":["a[1]","a[2]","b","always_pass"],
            "PASS_TO_PASS":["regression","not_observed"]}
    untouched = {"a[1]":"FAILED","a[2]":"ERROR","b":"FAILED","always_pass":"PASSED","regression":"PASSED"}
    gold = dict.fromkeys(untouched,"PASSED")
    targets, maintained = calibrated_cases(task,untouched,gold)
    assert maintained == ["regression"]
    assert score_cases(targets,maintained,untouched)["functional_grade"] == 0
    partial = score_cases(targets,maintained,{"a[1]":"PASSED","b":"SKIPPED","regression":"FAILED"})
    assert partial["functional_grade"] == 25
    assert partial["target_passed"] == 1 and partial["target_count"] == 3
    assert partial["regression_counts"] == {"FAILED":1}
    assert partial["targets"]["a[2]"]["after"] == "NOT_OBSERVED"
    assert score_cases(targets,maintained,gold)["functional_grade"] == 100


def test_collection_error_qualifies_only_the_blocked_module():
    task = {"instance_id":"example","FAIL_TO_PASS":["a.py::x","b.py::y"],"PASS_TO_PASS":[]}
    baseline = {"a.py":"ERROR"}
    gold = dict.fromkeys(task["FAIL_TO_PASS"],"PASSED")
    targets, maintained = calibrated_cases(task,baseline,gold)
    assert targets == {"a.py::x":"COLLECTION_ERROR"}
    assert score_cases(targets,maintained,baseline)["regression_pass_fraction"] is None
    with pytest.raises(ValueError,match="No calibrated"):
        calibrated_cases(task,{},gold)


def test_only_confirmed_in_repo_editor_writes_count():
    history = [{"message":"<uploaded_files>\n/workspace/src\n</uploaded_files>"}]
    for path,result in [("/workspace/no.py","File created successfully at: /workspace/no.py"),
                        ("/workspace/src/bad.py","ERROR: denied"),
                        ("/workspace/src/ok.py","File created successfully at: /workspace/src/ok.py")]:
        event_id = len(history)
        args = {"command":"create","path":path}
        call = {"id":"t","function":{"arguments":json.dumps(args)}}
        meta = {"function_name":"str_replace_editor","tool_call_id":"t",
                "model_response":{"choices":[{"message":{"tool_calls":[call]}}]}}
        history.extend([{"id":event_id,"source":"agent","action":"run_ipython","tool_call_metadata":meta},
                        {"source":"agent","observation":"run_ipython","cause":event_id,"content":result}])
    history.append({"source":"agent","observation":"error","content":"Missing required parameters for function"})
    trace = trace_metrics(history)
    assert trace["decoded_tool_actions"] == 3 and trace["malformed_tool_observations"] == 1
    assert trace["confirmed_in_repo_editor_writes"] == 1 and trace["first_confirmed_editor_write_turn"] == 3


def test_pairing_reports_missing_and_does_not_impute():
    assert not paired_summary([],20)["complete"]
    summary = paired_summary([(0,50),(100,75),(0,0)],4)
    assert summary["mean_delta"] == pytest.approx(25/3)
    assert (summary["wins"],summary["losses"],summary["ties"]) == (1,1,1)
    assert not summary["complete"]


def test_script_invocations_are_observed_separately_from_runners():
    commands = ["cd '/workspace/repo A' && python test_wvm.py", "python3 -u /workspace/reproduce_error.py",
                "echo 'python test_wvm.py'", "python -m pytest", "python app.py test_wvm.py",
                "python -c 'print(1)' test_wvm.py", "python test_missing_observation.py"]
    history = [{"source":"agent","action":"run","id":i,"args":{"command":cmd}} for i,cmd in enumerate(commands)]
    history.extend({"observation":"run","cause":i,"extras":{"exit_code":1}} for i in range(len(commands)-1))
    found = reproduction_commands(history)
    assert [record["script"] for record in found] == ["test_wvm.py","/workspace/reproduce_error.py"]
    assert all(record["exit_code"] == 1 for record in found)


def test_truncated_parameters_need_individual_control_and_prediction_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr("swe_study.common.ROOT", tmp_path)
    short = r"test_brain.py::test_uninferable[\n"
    broken, passing = (short + text + "]" for text in (" daniel_age", " other"))
    sql = "test_config.py::test_inline[--"
    dialects = [sql + " " + name + "]" for name in ("one", "two", "three", "four")]
    row = {"instance_id": "example", "FAIL_TO_PASS": [short, sql], "PASS_TO_PASS": ["test_brain.py::test_ok"]}
    (tmp_path/"grading_dataset_enriched.json").write_text(json.dumps([row]))

    def test_log(name, lines):
        path = tmp_path/name
        path.write_text(">>>>> Start Test Output\n" + "\n".join(lines) + "\n>>>>> End Test Output\n")
        return str(path)

    gold = test_log("gold.log", ["PASSED " + name for name in [broken, passing, *dialects]])
    before = test_log("before.log", ["FAILED " + broken + " - AttributeError", "PASSED " + passing,
                                      *["FAILED " + name + " - AssertionError" for name in dialects]])
    baseline = tmp_path/"observed.json"
    baseline.write_text(json.dumps({"log": before, "statuses": {short:"PASSED", sql:"FAILED"}}))
    calibration = {"gold_control": str(tmp_path), "gold_log": gold, "baseline": str(baseline),
                   "targets": {sql:"FAILED"}, "maintained": row["PASS_TO_PASS"]}
    targets, maintained, _, groups = calibrated_parameters(calibration)
    assert targets == dict.fromkeys([broken, *dialects], "FAILED")
    assert maintained == row["PASS_TO_PASS"]
    predicted = test_log("patch.log", ["PASSED " + passing, "PASSED " + dialects[0],
                                       "FAILED " + dialects[1] + " - assertion - detail"])
    statuses = parameter_statuses(predicted, groups, {short:"PASSED", sql:"PASSED"})
    grade = score_cases(targets, maintained, statuses)
    assert grade["targets"][broken]["after"] == "NOT_OBSERVED"
    assert grade["targets"][dialects[1]]["after"] == "FAILED"
    assert grade["functional_grade"] == 12.5


def test_rejections_outside_writes_undo_and_post_edit_checks_are_distinct():
    history = [{"message": "<uploaded_files>\n/workspace/repo\n</uploaded_files>"}]

    def editor(command, path, response, **kwargs):
        event_id = len(history)
        args = {"command": command, "path": path, **kwargs}
        call = {"id":"t", "function":{"arguments":json.dumps(args)}}
        meta = {"function_name":"str_replace_editor", "tool_call_id":"t",
                "model_response":{"choices":[{"message":{"tool_calls":[call]}}]}}
        history.extend([{"id":event_id, "source":"agent", "action":"run_ipython", "tool_call_metadata": meta},
                        {"id":event_id+1, "observation":"run_ipython", "cause":event_id, "content":response}])
        return event_id

    def shell(command, exit_code):
        event_id = len(history)
        history.extend([{"id":event_id, "source":"agent", "action":"run", "args":{"command":command}},
                        {"id":event_id+1, "observation":"run", "cause":event_id, "extras":{"exit_code":exit_code}}])

    package = "/testbed/src/a.py"
    editor("create", package, "RuntimeError: No active exception to reraise")
    editor("create", "/workspace/repro.py", "File created successfully at: /workspace/repro.py", file_text="x")
    shell("python /workspace/repro.py", 0)
    assert observed_traits(history,"sqlfluff/sqlfluff",{"src/a.py"})["checks_after_last_confirmed_source_edit"] is None
    editor("str_replace", package, "The file /testbed/src/a.py has been edited.")
    shell("cd /testbed && sqlfluff lint q.sql", 65)
    last = editor("undo_edit", package, "Last edit to /testbed/src/a.py undone successfully.")
    shell("python /workspace/create_dicom.py", 0)
    shell("python -m pytest tests", 1)
    traits = observed_traits(history,"sqlfluff/sqlfluff",{"src/a.py"})
    assert traits["editor_rejections"] == 1 and traits["editor_outcomes"]["missing_file_text"] == 1
    assert traits["editor_events"][1]["repo_path"] is None and traits["editor_events"][1]["outcome"] == "written"
    assert traits["last_confirmed_submitted_source_edit_id"] == last
    assert [c["kind"] for c in traits["verification_commands"]] == ["named_reproduction", "project_cli", "test_runner"]
    assert [c["script"] for c in traits["other_python_scripts"]] == ["/workspace/create_dicom.py"]
    check, = traits["checks_after_last_confirmed_source_edit"]
    assert (check["kind"], check["exit_code"], check["observation_id"]) == ("test_runner", 1, check["action_id"]+1)


def test_tool_guide_uses_actual_checkout_and_preserves_validation():
    from swe_study.agent_protocol import configure_editor_arguments, configure_evaluator
    evaluator = SimpleNamespace(get_config=None, initialize_runtime=None, get_instruction=lambda *_:"issue",
                                _get_swebench_workspace_dir_name=lambda row:row["repo"])
    configure_evaluator(evaluator, use_microagents=False, output_dir="unused")
    guide = evaluator.get_instruction({"repo":"example"},None)
    assert "<parameter=command>view</parameter>\n<parameter=path>/workspace/example</parameter>" in guide

    class InvalidCall(Exception):
        pass

    def reject(*_):
        raise InvalidCall("missing command")

    converter = SimpleNamespace(FunctionCallValidationError=InvalidCall, _extract_and_validate_params=reject)
    configure_editor_arguments(converter)
    with pytest.raises(InvalidCall,match="missing command.*rejected call did not run"):
        converter._extract_and_validate_params({}, [], "str_replace_editor")
    with pytest.raises(InvalidCall,match="^missing command$"):
        converter._extract_and_validate_params({}, [], "execute_bash")


def test_runtime_cleanup_never_selects_another_workers_containers():
    spec = importlib.util.spec_from_file_location("owned_runtime", ROOT/"scripts/owned_runtime_entry.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    removed = []
    upstream = SimpleNamespace(remove_all_containers=removed.append,
                               remove_all_runtime_containers=lambda:None, CONTAINER_NAME_PREFIX="openhands-runtime-")
    worker = "20261130T193845-09e37959"
    prefix = "openhands-runtime-cs6158-"+worker+"-"
    module.restrict_cleanup(upstream, worker)
    upstream.remove_all_containers("openhands-runtime-")
    upstream.remove_all_containers(prefix+"abc123")
    upstream.remove_all_containers("openhands-runtime-cs6158-other")
    assert removed == [prefix,prefix+"abc123"]
    with pytest.raises(ValueError):
        module.restrict_cleanup(upstream,"")


def test_selected_panel_matches_frozen_anchors_and_has_no_known_leakage():
    manifest = read_json("manifests/development20_v1.json")
    rows = suite_rows("development20")
    assert [r["instance_id"] for r in rows] == manifest["instance_ids"]
    assert manifest["anchors"] == read_json("manifests/dev_tasks.json")["instance_ids"]
    assert set(manifest["anchors"]) <= set(manifest["instance_ids"])
    assert len({r["repo"] for r in rows}) == 6
    used = {json.loads(s)["instance_id"] for s in (ROOT/"data/metadata/provenance.jsonl").read_text().splitlines()}
    denied = [r for r,_ in records("data/raw/swebench/verified")]
    denied += [r for r,_ in records("data/raw/swegym/tasks") if r["instance_id"] in used]
    for field in ("instance_id","problem_statement","patch"):
        assert {normalize_text(r[field]) for r in rows}.isdisjoint({normalize_text(r[field]) for r in denied})
    for row in rows:
        assert row["FAIL_TO_PASS"]
        if row["instance_id"] not in manifest["anchors"]:
            assert row["PASS_TO_PASS"]
