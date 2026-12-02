"""Limit the pinned runtime's exit hooks to the owning project worker."""
import atexit
import re


def restrict_cleanup(runtime_module, run_id):
    if not re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{8}", run_id):
        raise ValueError("Invalid project worker ID")
    prefix = "openhands-runtime-cs6158-" + run_id + "-"
    original = runtime_module.remove_all_containers
    atexit.unregister(runtime_module.remove_all_runtime_containers)

    def remove_owned(requested):
        # Runtime.close() defaults to the global prefix, even for its bound
        # per-instance atexit callback. An explicit instance is narrower still.
        if requested == runtime_module.CONTAINER_NAME_PREFIX:
            requested = prefix
        if requested.startswith(prefix):
            original(requested)

    runtime_module.remove_all_containers = remove_owned
