# Agent directory-view audit — 2026-11-29

The reported 1.5B and 7B development runs both completed five paired tasks with
zero resolutions in either condition. Those are recorded outcomes, but the
trajectories expose a reproducible tool defect that prevents treating the zero
scores as a clean measurement of model capability or LoRA benefit.

## Evidence and cause

The user supplied the first three server completions per task and condition from
NERSC `results/cloud_serve/20261129T190932-6f5a59f5/events.jsonl`.
These are remote observations supplied in chat, not live local reads of NERSC.

The directory `view` tool repeatedly returned a heading and only the repository
root path. In the same run, `execute_bash` with `ls` showed the actual repository
files. Several agents consequently described the repository as empty, guessed
nonexistent child directories, or repeated directory views. The adapter's pvlib
and astroid traces also show invalid directory `view_range` calls. Those invalid
parameters are model behavior; they are not repaired or silently accepted.

The pinned evaluator's
`vendor/SWE-Gym-OpenHands/evaluation/swe_bench/scripts/setup/instance_swe_entry.sh`
creates `/workspace/<repository>` as a symlink to `/testbed`. The installed,
pinned `openhands-aci==0.1.0` editor's `OHEditor.view` uses:

```bash
find /workspace/<repository> -maxdepth 2 -not -path '*/\.*'
```

Without a symlink-following option, `find` visits the starting link but does not
enumerate its target. This exactly reproduces the observed root-only result.
`find -H` follows the starting link while leaving nested symlinks untraversed.

This confirms an integration defect and a plausible contributor to multiple
loops. It does not establish that correcting it will yield resolved tasks.
Other traces already show reasoning failures, including placeholder code and
guessed reproduction commands. Context pressure remains a separate hypothesis.

The `</function` stop string is intentional: the pinned OpenHands converter
restores the closing delimiter. Later successful command/editor observations
show that these sampled tool calls were parsed and executed. Their truncated
closing tags alone are not evidence of a broken tool parser.

## Correction and validation

The project runtime now installs a version-checked, idempotent editor overlay in
each runtime's Jupyter kernel before its first IPython/editor action. Only
directory views whose starting path is a symlink change: their listing command
uses `find -H` and a shell-quoted path. The agent's original action, tool call,
and returned observation are passed through. Ordinary directory/file views,
editing history, undo and parameter validation retain the pinned behavior.
The overlay does not modify task source, reference patches or tests.

`tests/test_editor_directory_view.py` uses the real installed editor and real
Linux symlinks to reproduce the original defect and verify the correction,
including nested-link behavior, hidden-file filtering, quoted paths, editing
and undo. Runtime tests also verify one bootstrap per kernel and that a failed
bootstrap prevents execution of the agent action.

The CPU preparation check now exercises directory view through a temporary
symlink to the task checkout and verifies that descendants appear under that
alias, including when long listings are bounded by the editor. Its old file-only
view/edit check under `/testbed` did not test
the agent-facing workspace alias and therefore missed this defect. Preparation
records `workspace_directory_view.json`; the runtime records
`editor_directory_overlay.json` with the bootstrap hash.

## Interpretation and next work

`valid_comparison: true` in the old summary means all expected episodes were
graded and no stored error was classified as a blocking error. It does not
certify tool correctness. Preserve both original studies, trajectories, token
ledgers and summaries; report this known integration limitation alongside them.

Do not overwrite original predictions, reset their token ledgers, or merge
corrected episodes into those studies. The runtime source hash changes, so a
corrected benchmark requires a separate state and separate server ledgers for
every compared model/condition. First run the strengthened CPU preparation
check against a real NERSC runtime, then validate one explicitly separate agent
diagnostic before committing to new full comparisons. The local editor tests
are real editor validation, not evidence of NERSC container execution or improved
model performance. Prompt/context changes should be investigated independently
so their effects are not conflated with this directory-listing correction.

Local validation: `results/cloud_evaluation_validation/20261129T204733-7d16ee82/`
recorded 129 passing CPU tests, including the real-editor regression. Installer
guards, backups and idempotence passed in
`results/evaluation_installer_validation/20261129T204822-f6404035/`.
At the end of this local audit the correction has not been installed on NERSC.
