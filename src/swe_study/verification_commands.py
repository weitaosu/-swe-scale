"""Classify directly invoked commands with a matching shell observation."""
from pathlib import PurePosixPath
import re
import shlex


def command_kind(command, repo):
    # Accept one direct invocation or a single `cd DIR &&` prefix.
    invocation = re.sub(r"""^\s*cd\s+(?:'[^']*'|"[^"]*"|[^\s;&|]+)\s*&&\s*""", "", command)
    if re.search(r"[;&|\n<>`$]", invocation):
        return None
    try:
        args = shlex.split(invocation)
    except ValueError:
        return None
    if not args:
        return None
    exe = PurePosixPath(args[0]).name
    if exe in {"pytest", "py.test"}:
        return {"kind": "test_runner"}
    if repo == "sqlfluff/sqlfluff" and exe == "sqlfluff" and args[1:2] == ["lint"]:
        return {"kind": "project_cli"}
    if not re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", exe):
        return None
    args = args[1:]
    while args and args[0] in ("-u", "-B", "-O", "-I"):
        args = args[1:]
    if args[:2] in (["-m", "pytest"], ["-m", "unittest"]):
        return {"kind": "test_runner"}
    if not args or args[0].startswith("-") or not args[0].lower().endswith(".py"):
        return None
    named = re.fullmatch(r"(?:test(?:_[\w.-]+)?|[\w.-]+_test|repro[\w.-]*)\.py",
                         PurePosixPath(args[0]).name, re.I)
    return {"kind": "named_reproduction" if named else "other_python_script", "script": args[0]}


def observed_commands(history, repo=None):
    observations = {e["cause"]: e for e in history if e.get("observation") == "run" and "cause" in e}
    records = []
    for event in history:
        if event.get("source") != "agent" or event.get("action") != "run":
            continue
        obs = observations.get(event.get("id"))
        if obs is None:
            continue
        command = event["args"]["command"]
        detail = command_kind(command, repo)
        if detail:
            records.append({**detail, "command": command, "action_id": event["id"],
                            "observation_id": obs.get("id"), "exit_code": obs.get("extras", {}).get("exit_code")})
    return records


def reproduction_commands(history):
    return [{k: r[k] for k in ("command", "script", "action_id", "exit_code")}
            for r in observed_commands(history) if r["kind"] == "named_reproduction"]
