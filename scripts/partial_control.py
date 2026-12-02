#!/usr/bin/env python3
"""Run the pinned harness on a prepared image, including real no-patch controls."""
import argparse
from contextlib import closing
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/SWE-bench")]
from swe_study.audit import Run
from swe_study.benchmark import suite_rows
from swe_study.common import local_path, read_json, setup_environment, write_json
from swe_study.docker_storage import require_storage
from swe_study.evaluation import load_grading_task, merge_grading_metadata, normalize_patch_transport
from swe_study.storage import StorageGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--extra", choices=("baseline", "gold", "prediction"))
    parser.add_argument("--episode")
    args = parser.parse_args()
    setup_environment()
    require_storage()
    StorageGuard().check()
    prepared = read_json(args.prepared)
    key = prepared["instance_id"]
    row = next(r for r in suite_rows("development20") if r["instance_id"] == key)
    row = merge_grading_metadata(row, load_grading_task(key))
    import docker
    from swebench.harness.run_evaluation import run_instance
    from swebench.harness.utils import make_test_spec
    from swebench.harness.grading import get_logs_eval
    spec = make_test_spec(row)
    spec.image = prepared["base_image_id"]
    patch = ""
    if args.extra:
        from swe_study.partial_grading import supplemental_spec
        spec = supplemental_spec(spec)
        if args.extra == "gold":
            patch = row["patch"]
        elif args.extra == "prediction":
            item = read_json(args.episode)
            if item["instance_id"] != key or item["prepared_image_identity"]["base_image_id"] != spec.image:
                raise ValueError("Supplemental prediction does not match the task and image")
            patch = normalize_patch_transport(item["prediction"]["model_patch"])[0]
    with Run("partial_control", vars(args)) as run, closing(docker.from_env()) as client:
        assert client.images.get(prepared["base_image"]).id == spec.image
        pred = {"instance_id": key, "model_name_or_path": args.extra or "untouched", "model_patch": patch}
        os.chdir(run.path)
        result = run_instance(spec, pred, client, run.id, timeout=1800, skip_patch=not patch)
        if not result or not isinstance(result[1], dict):
            raise RuntimeError("Control did not produce a per-task report")
        log, = run.path.rglob("test_output.txt")
        statuses, found = get_logs_eval(spec, str(log))
        if not found or not statuses or result[1][key].get("infra_failure"):
            raise RuntimeError(f"Control has no usable test evidence: {log}")
        write_json(run.path / "observed.json", {"instance_id": key, "image": spec.image,
                   "kind":args.extra or "untouched", "statuses":statuses, "log":str(log.relative_to(ROOT)),
                   "report":result[1][key], "prepared":str(local_path(args.prepared).relative_to(ROOT))})


if __name__ == "__main__":
    main()
