"""One local paired run of the frozen development tasks, with official grading."""
from collections import Counter
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))
from swe_study.audit import Run
from swe_study.common import assert_local_port_available, read_json, setup_environment, write_json
from swe_study.storage import StorageGuard

adapter = "checkpoints/cloud/qwen-3b-32k-1gpu-step-resume-v1"
state = "results/benchmark_local_3b_checkout_prompt_v1"
suite = root / state / "development"
setup_environment()
if sys.argv[1:] == ["serve"]:
    from swe_study.serving import serve
    with Run("local_3b_corrected_five_server", {"adapter": adapter, "state": state}) as run:
        serve(run, "models/Qwen2.5-Coder-3B-Instruct", adapter, paired=True,
              context_policy="history-window-v2", task_file=suite / "task_budgets.jsonl",
              budget_ledger_dir=suite / "token_ledgers")
    sys.exit()

with Run("local_3b_corrected_five", {"adapter": adapter, "state": state, "suite": "development"}) as run:
    (run.path / "driver.py").write_bytes(Path(__file__).read_bytes())
    guard = StorageGuard()
    guard.check(5 * 10**9)
    def stage(name, timeout):
        run.command([root / ".envs/eval/bin/python", root / "scripts/cloud_benchmark.py", name,
                     "--suite", "development", "--state", state, "--adapter", adapter, "--max-tasks", "5"],
                    guard=guard, timeout=timeout)

    run.command(["nvidia-smi"], timeout=30)
    stage("prepare", 18000)
    import torch
    device = torch.cuda.get_device_name(0)
    if "4090" not in device:
        raise RuntimeError("Expected RTX 4090; found " + device)
    assert_local_port_available(8615)
    with (run.path / "server.stdout.log").open("w") as out, (run.path / "server.stderr.log").open("w") as err:
        server = subprocess.Popen([sys.executable, __file__, "serve"], stdout=out, stderr=err, cwd=root)
        try:
            deadline = time.monotonic() + 600
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8615/health", timeout=3) as response:
                        health = json.load(response)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("Local paired server failed to start: " + str(run.path))
            assert health["paired"] and health["adapter"] == adapter
            write_json(run.path / "health.json", health)
            stage("predict", 18500)
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(35)
                except subprocess.TimeoutExpired:
                    server.terminate()
                    server.wait(30)
    stage("grade", 18000)
    stage("summary", 180)
    summary = read_json(suite / "summary.json")
    assert summary["complete"]
    rows = []
    for task in read_json("manifests/dev_tasks.json")["instance_ids"]:
        for condition in ("base", "adapter"):
            item = read_json(suite / "tasks" / task / (condition + ".json"))
            grader = read_json(root / item["grader"] / "grade_validation.json")
            assert item["status"] == "graded" and item["resolved"] == (task in grader["resolved_ids"])
            output, = (root / item["agent_run"] / "openhands").rglob("output.jsonl")
            history = json.loads(output.read_text())["history"]
            actions = Counter(event["action"] for event in history if event.get("source") == "agent" and "action" in event)
            errors = [str(event.get("content", ""))[:250] for event in history
                      if event.get("observation") == "error" or str(event.get("content", "")).lstrip().startswith("ERROR:")]
            patch = item["prediction"]["model_patch"]
            rows.append(dict(task=task, condition=condition, resolved=item["resolved"], patch_chars=len(patch),
                             files=re.findall(r"(?m)^diff --git (.+)$", patch), stop=item.get("agent_error"),
                             actions=dict(actions), errors=errors[:4], grader=item["grader"]))
    report = dict(device=device, summary=summary, episodes=rows)
    write_json(run.path / "results.json", report)
    print(json.dumps(report, indent=2))
