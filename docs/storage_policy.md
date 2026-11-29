# Project storage policy

The user explicitly removed the project incremental storage cap. The application
no longer rejects an operation because growth exceeds 70 GB, including when an
older baseline still records `max_incremental_bytes: 70000000000`. That old field
does not re-enable the retired cap. New cloud setups record it as JSON `null`.

The 25 GB free-space floor remains in effect. Each operation reserves its
estimated additional bytes and checks the project filesystem and any separately
recorded container filesystem. Actual NERSC/user/filesystem quotas still apply.
Storage growth is still measured and reported; it is not a project growth limit.

For an existing NERSC runtime, pull the updated helper without downloading the
large archive again, then apply the change on that server:

```bash
GIT_LFS_SKIP_SMUDGE=1 git -C "$HOME/swe-study-source" pull --ff-only
python3 "$HOME/swe-study-source/scripts/remove_storage_cap.py" \
  --root "$SCRATCH/swe-study-a100"
```

The helper checks the existing cloud baseline hash before any change, backs up
the old source/policy under `.cache/storage-policy-backups/`, and records the
change in `logs/storage-policy-*.json`. It sets the cap field to `null` and updates
the cloud marker's expected hash. Captured initial disk usage, project usage,
timestamps and free-space floor remain unchanged: this is a policy change, not
a new measurement baseline. It also removes the old enforcement in extracted
runtime source and changes the default for future setups. Unfamiliar sources or
inconsistent cloud baseline hashes are preserved for inspection.

To verify from the existing NERSC CPU shell:

```bash
cd "$SCRATCH/swe-study-a100"
source cloud/nersc/container_env.sh
.envs/eval/bin/python - <<'PY'
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'src'))
from swe_study.storage import StorageGuard
print(json.dumps(StorageGuard().check(15_000_000_000), indent=2))
PY
```

`incremental_cap_enabled` must be `false`. A failure about available space,
container storage identity/path, or an actual site quota is separate from the
retired growth cap. Already-running Python processes keep imported code; finish
or restart the affected launcher before expecting the new behavior.

Previous archives and dated logs deliberately retain their old policy as
historical evidence. Their records do not describe the newly authorized policy.
