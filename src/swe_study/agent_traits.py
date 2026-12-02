"""Post-hoc behavior diagnostics; none of these observations earn repair credit."""
from collections import Counter
import json
from pathlib import PurePosixPath
import re

from .verification_commands import observed_commands


def editor_result(action, args, observation):
    if not observation:
        return "unobserved"
    text = observation.get("content","").lstrip()
    line = text.partition("\n")[0]
    if action == "create" and args.get("file_text") is None and "RuntimeError: No active exception to reraise" in text:
        return "missing_file_text"
    if text.startswith("ERROR:"):
        # Error details may contain snippets of model-supplied code further down.
        detail = text.partition("\n")[2]
        for fragment, label in (("The path ","path_missing"),("File already exists at:", "already_exists"),
                                ("Multiple occurrences of old_str", "ambiguous_match"),
                                ("did not appear verbatim", "no_verbatim_match"),
                                ("is required for command", "missing_argument"),
                                ("view_range", "invalid_view_range"),("No edit history", "no_edit_history")):
            if fragment in detail and (label!="path_missing" or "does not exist" in detail):
                return label
        return "other_rejection"
    if action=="view" and line.startswith(("Here's the result of running","Here's the files and directories")):
        return "viewed"
    if action=="create" and line.startswith("File created successfully at:"):
        return "written"
    if action in {"str_replace","insert"} and "has been edited." in line:
        return "written"
    if action=="undo_edit" and line.startswith("Last edit to ") and "undone successfully" in line:
        return "undone"
    return "unclassified"


def observed_traits(history, repo, package_files):
    observations = {e["cause"]:e for e in history if "cause" in e and "observation" in e}
    match = re.search(r"<uploaded_files>\s*([^\n<]+)",history[0].get("message",""))
    roots = [PurePosixPath("/testbed")]
    if match:
        roots.append(PurePosixPath(match[1].strip()))
    commands = observed_commands(history, repo)
    checks = [c for c in commands if c["kind"] != "other_python_script"]
    edits = []
    plain_messages = 0
    for event in history:
        if event.get("source")!="agent" or "action" not in event:
            continue
        meta = event.get("tool_call_metadata") or {}
        event_id = event["id"]
        obs = observations.get(event_id)
        if event["action"]=="message" and not meta:
            plain_messages += 1
        if meta.get("function_name")!="str_replace_editor":
            continue
        calls = meta["model_response"]["choices"][0]["message"]["tool_calls"]
        call, = [c for c in calls if c["id"]==meta["tool_call_id"]]
        args = json.loads(call["function"]["arguments"])
        path = PurePosixPath(args.get("path",""))
        relative = next((str(path.relative_to(root)) for root in roots
                         if ".." not in path.parts and path.is_relative_to(root)),None)
        command = args["command"]
        edits.append({"action_id":event_id, "observation_id":obs.get("id") if obs else None,
                      "command":command,"path":str(path),"repo_path":relative,
                      "outcome":editor_result(command,args,obs)})
    writes = [e for e in edits if e["outcome"] in {"written","undone"} and e["repo_path"] in package_files]
    last = max((e["action_id"] for e in writes),default=None)
    after = [c for c in checks if last is not None and c["action_id"]>last]
    outcomes = Counter(e["outcome"] for e in edits)
    rejected = sum(n for kind,n in outcomes.items() if kind not in {"viewed","written","undone","unobserved","unclassified"})
    return {"plain_assistant_messages":plain_messages,"editor_commands":dict(Counter(e["command"] for e in edits)),
            "editor_outcomes":dict(outcomes),"editor_rejections":rejected,"editor_events":edits,
            "verification_commands":checks, "other_python_scripts":[c for c in commands if c["kind"]=="other_python_script"],
            "last_confirmed_submitted_source_edit_id":last,
            "submitted_source_files_with_confirmed_edits":sorted({e["repo_path"] for e in writes}),
            "checks_after_last_confirmed_source_edit":after if last is not None else None}
