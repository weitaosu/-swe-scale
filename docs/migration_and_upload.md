# Preserve trained artifacts before moving servers

## What the Git audit found

The fetched local `main` and `origin/main` matched at `8da6a74` when checked.
The remote is `https://github.com/weitaosu/-swe-scale.git`.
This proves the existing commits were pushed; it does not prove ignored artifacts
were uploaded. The committed NERSC export is dated 2026-11-24 03:16 UTC and is
older than the subsequently pasted November 29 benchmark results.

**The three completed NERSC adapters are not in the checked Git tree.**
`.gitignore` excludes `checkpoints/`, including every adapter weight, intermediate
checkpoint, optimizer state and RNG state. It also excludes detailed result logs
and source snapshot ZIPs. Uploaded `experiment.json` and loss reports cannot
reconstruct the trained weights. The local checkpoint directory contains older
pilot/probe runs, not `checkpoints/cloud/` from NERSC. Those local runs are also
ignored and are not backed up by a normal Git push.

Git LFS 3.4.1 is available in the workstation WSL environment. Its availability
on NERSC still needs to be checked. GitHub rejects ordinary Git files larger
than 100 MiB; the 3B adapter alone is about 115 MB, so do not force-add checkpoint
weights to ordinary Git. The new `.gitattributes` puts migration archive parts
in Git LFS. LFS storage/bandwidth quotas still apply; a pointer in Git alone is
not proof that the binary object reached GitHub.

## Bundle contents and limits

`scripts/migrate_results.py` defaults to requiring all three completed adapters:

- `checkpoints/cloud/qwen-1.5b-32k-61871419`
- `checkpoints/cloud/qwen-3b-32k-1gpu-step-resume-v1`
- `checkpoints/cloud/qwen-7b-32k-2gpu-step-resume-v1`

The exporter includes **all existing files under checkpoints**, not just the
three final adapters: retained step checkpoints, optimizer/scheduler states,
RNG states, tokenizer files, trainer states and experiment metadata all travel.
It also includes processed data and metadata, configurations, project source,
tests, documentation, available results, full logs and source snapshot ZIPs.
Base-model configuration/tokenizer files are included; pretrained weight files
under `models/` are omitted. Download those weights again at the revisions in
`manifests/model_files.json`. Training data hashes and adapter hashes are checked
against available experiment and validation records during export.

Python environments, caches, tokenized caches, raw downloadable data, Git objects,
container images, `dist/`, `.env`, and redundant `preservation.tar` copies are
omitted. Recreate these from the saved requirements, pinned asset/source manifests
and build logs. Vendor Git HEADs, dirty binary patches, deleted-file lists and
modified/untracked file contents are recorded. Re-download each vendor repository
at its captured HEAD, apply its recorded patch to that clean checkout, then overlay
the archived vendor files. Patches are in the bundle manifest's `vendor_changes`.
Files that exist only on an old server cannot be recovered by running this on a
different machine. The local pilot checkpoints need a separate workstation export
if those historical runs must also be preserved.

The archive is streamed directly into 1 GiB parts, with no extra whole-tar copy.
The user removed the project growth cap. The exporter still checks the 25 GB
free-space floor before starting and reserves space for both archive parts and
Git LFS's additional object copy. Actual filesystem quotas still apply. If that
check fails, preserve the failed check and free verified redundant artifacts;
do not reset the measured baseline or move files to hide their usage.
Pause writers before exporting. An `INCOMPLETE.json` marker means the bundle is
not accepted. Verification checks part hashes and every archived file's hash.

## Export and upload on NERSC

First push the migration helper, tests, `.gitattributes` and this guide from the
workstation. On NERSC, update the source checkout, then check LFS:

```bash
git -C "$HOME/swe-study-source" pull --ff-only
git lfs version
```

If LFS is unavailable, stop before staging large files and install it through
the site's supported user/module mechanism. Do not stage archive parts as plain
Git blobs. No GPU is required for this migration.

Keep the upload checkout inside the existing project so its LFS object copies
remain counted by project storage accounting. Use a fresh clone; this avoids
mixing generated artifacts with the user's existing Git index:

```bash
cd "$SCRATCH/swe-study-a100"
source cloud/nersc/container_env.sh
export UPLOAD_GIT="$PWD/.cache/migration-git"

# Run once; preserve any existing directory rather than overwriting it.
test ! -e "$UPLOAD_GIT" &&
git clone https://github.com/weitaosu/-swe-scale.git "$UPLOAD_GIT"

git -C "$UPLOAD_GIT" lfs install --local

.envs/train/bin/python "$HOME/swe-study-source/scripts/migrate_results.py" \
  plan --root "$PWD"
```

Review `missing_required_files`; it must be empty. Stop benchmark/training writers,
then create the export. Keep this shell open so `STAMP` remains defined:

```bash
export STAMP="nersc-$(date -u +%Y%m%dT%H%M%SZ)"
export BUNDLE="$UPLOAD_GIT/artifacts/migration/$STAMP"

.envs/train/bin/python "$HOME/swe-study-source/scripts/migrate_results.py" \
  export --root "$PWD" \
  --output ".cache/migration-git/artifacts/migration/$STAMP"

test ! -e "$BUNDLE/INCOMPLETE.json"
```

Run upload commands only after a successful export; keep stages separate so a
failed command cannot be mistaken for a completed backup:

```bash
git -C "$UPLOAD_GIT" check-attr filter -- \
  "artifacts/migration/$STAMP/payload.tar.part-00000"
# Must report: filter: lfs

git -C "$UPLOAD_GIT" add -- "artifacts/migration/$STAMP"
git -C "$UPLOAD_GIT" lfs status
git -C "$UPLOAD_GIT" diff --cached --stat

git -C "$UPLOAD_GIT" commit -m "Preserve NERSC trained adapters and complete result records"
git -C "$UPLOAD_GIT" lfs fsck
git -C "$UPLOAD_GIT" push origin main

git -C "$UPLOAD_GIT" rev-parse HEAD
git -C "$UPLOAD_GIT" ls-remote origin refs/heads/main
```

The two commit IDs must match. Save the commit ID and bundle name. A push error,
LFS quota rejection, missing binary object, or incomplete export means migration
is not finished. Preserve all originals. This helper does not delete anything
or automatically run `git add`, commit, push, or cleanup.

## Verify independently on the destination server

Install Git LFS there, clone the repository, and fetch the actual objects:

```bash
git clone https://github.com/weitaosu/-swe-scale.git swe-study-source
cd swe-study-source
git lfs install --local
git lfs pull
git lfs fsck

# Replace with the exact saved bundle name.
export BUNDLE="artifacts/migration/nersc-YYYYMMDDTHHMMSSZ"
python3 scripts/migrate_results.py verify --bundle "$BUNDLE"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
```

Use Python 3.11+ for the helper. A successful fresh download plus verification is
the acceptance check that the trained bytes are recoverable from GitHub. Only
then consider retiring the old server. A local checksum or successful push alone
does not establish an independently recoverable backup.

To restore, choose a **new empty runtime directory** with sufficient space:

```bash
# Set this deliberately for the destination; do not reuse an occupied directory.
export NEW_RUNTIME="$HOME/swe-study-restored"
test ! -e "$NEW_RUNTIME" && mkdir "$NEW_RUNTIME"
cat "$BUNDLE"/payload.tar.part-* | tar -xf - -C "$NEW_RUNTIME"
```

The archive stores paths relative to the project root. Do not extract on top of
the source Git checkout. Preserve old host storage manifests as historical
evidence; configure fresh accounting and container storage for the new host
before image operations. Old absolute NERSC paths, sockets and image availability
are not portable operational settings. Recreate the environments and exact base
models, recheck the data/model hashes, and run adapter reload/validation before
continuing inference. Rebuild and control-test task environments separately.
Logs and provenance retain their original paths and should not be rewritten to
pretend they were produced on the new host.

## Workstation pilot runs

The same helper can export the local project with repeated `--adapter` options
pointing to existing pilot runs instead of the three NERSC defaults. All local
checkpoint files are still included. Use the same checksummed LFS upload and
fresh-download verification procedure. Do not mix this historical export with
the NERSC result snapshot or label it as the completed cloud training.

## References

- [GitHub ordinary-file size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
- [Git LFS storage and per-file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)
