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
At the end of that initial local audit the correction had not been installed on NERSC.

## Follow-up: confirmed context eviction and v2 correction

The user subsequently supplied four completed 1.5B `editor_v3` trajectories and
the matching context-window records from NERSC server run
`results/cloud_serve/20261129T210739-84f866b8`. These are user-supplied remote
observations, not direct local access to NERSC. The directory overlay is active
and lists real repository files. All four patches are empty. The base pvlib
episode writes a placeholder outside the Git checkout and repeats a no-op edit;
the base pydicom episode repeatedly tries to create a file at the repository
directory path. Neither base episode undergoes context windowing. Those failures
are not explained by context eviction or by the fixed directory listing.

The LoRA episodes do encounter substantial context pressure. On pvlib turn 4,
an 11,519-token observation is reduced to 2,374 tokens after earlier exchanges
are removed. On pydicom, the `759:def dcmread` grep result survives turns 4 and
6 but disappears after subsequent full-file reads at turns 5 and 7. The v1
algorithm evicts older exchanges before clipping a large latest observation.
This confirms loss of useful findings and a plausible contributor to the
read/grep/read loop. It does not prove that retaining the finding will solve the
task, or that every zero score is caused by the runtime.

The new `history-window-v2` policy bounds observations before selecting which
exchanges to evict. It initially allocates 1,024 content tokens per large output,
prioritizes the two newest complete exchanges, and shares the available space
between their observations if necessary. After selecting exchanges it fills
spare space with original observation content. Small results remain verbatim
when they fit. Assistant actions, tool-call IDs and the public issue are never
rewritten; omissions and original-content hashes remain recorded. If two sets
of protected actions cannot fit, the oldest is removed as a complete exchange.
The legacy v1 policy remains selectable for historical reproduction.

The configured context stays at 8,192 total tokens, with 2,048 output tokens and
a 32,768 generated-token task budget. Model weights, decoding temperature,
reference patches and scoring are unchanged. V2 is an explicit protocol change:
preserve v1/editor_v3 records and use a fresh state and fresh ledgers such as
`results/benchmark_15b_context_v4`. The fixed directory overlay must remain
installed as well. The deployment sequence is in `cloud/EVALUATION_NERSC.md`.

`scripts/validate_context_window.py` exercises the reported read/grep/read
pattern with pinned OpenHands prompts and all three real Qwen tokenizers. It
checks that the location survives each repeated file read, demonstrates its
loss under v1, verifies the exact input bound, and leaves source histories
unchanged. These are synthetic histories and CPU tokenization, not generated
solutions. `scripts/replay_context_window.py` additionally audits original
saved server requests on NERSC without inference or ledger changes. Live model
behavior and improved task resolution still require a separate NERSC run.

## November 30: local 1.5B zero-score investigation

The [completed local comparison](results/local_full_behavior_audit/20261129T235937-6a0a3dac/report.md)
graded all ten episodes with the final NERSC 1.5B adapter and the corrected
directory listing and history window. Both conditions resolved 0/5. All five
gold controls passed; 158 model requests were recorded without an API error.
Eight predictions were empty. The adapter emitted 104 editor views and no
editor writes. Some base writes succeeded outside the repository and therefore
could not appear in a prediction.

* **Prompt mismatch:** All 439 processed training and 50 validation histories
  start the user turn at `<uploaded_files>`. None includes the Flask demonstration
  or GitHub microagent text. All five local inference prompts included the
  demonstration; four also included instructions about GitHub credentials and
  opening pull requests. In `configs/agent.yaml` these two upstream defaults
  are now off for both conditions. The actual CodeAct tool descriptions and
  public issue are retained, with an explicit path to the graded repository.
* **Edit transport:** The pinned XML converter called `.strip()` on every
  parameter, including the text to find, insert or replace. Its own serializer
  could not round-trip an indented Python edit. The agent adapter now preserves
  literal code and removes only the serializer's framing newline at each end
  of a multiline value. The pinned schema validation still runs. This matters
  when a write is attempted; it cannot explain a trajectory containing only reads.
* **Patch attribution:** The [SQLFluff control](results/benchmark_runtime_prepare/20261130T180512-f11bd472/checkout.json)
  found 2,532 committed mode-only differences between the image's setup and
  the frozen base. The pinned exporter compared against the latter, so a model
  that only read files appeared to produce a 388 KB patch. Fresh task containers
  now check tracked contents, index and untracked files before agent actions,
  switch from a chmod-only setup commit to the frozen commit when needed, and
  require an exact starting tree after `git add -A`. No post-hoc filtering is
  applied to model patches. The real runtime control exported only its test edit.
* **Local serving:** `scripts/study.py serve` now honors the same configured
  context policy and token caps as local rollout. The older single-model entry
  point defaulted to rejecting long histories; the completed local paired run
  already used v2, so this was not the cause of that run's zeros.

The [training audit](results/zero_score_training_audit/20261130T000159-39ad04bf/validation.json)
reproduced the target counts, including 1,156 labeled `str_replace` commands
in 400 retained histories. [Weight and generation diagnostics](results/zero_score_model_diagnostic/20261130T000415-1e14aa32/)
show active adapter weights and lower reference losses on edit transitions.
The old diagnostic's example-construction code looked for `START OF NEW TASK
DESCRIPTION`; the actual delimiter is `NEW TASK DESCRIPTION`. Its numerical
example ablation also included extra issue text and does not isolate the effect
of the example. The new prompt check uses the pinned evaluator and converter
directly. No change to training or to the official grader was indicated by these
findings.

The [pinned prompt and editor check](results/context_window_validation/20261130T183510-a3a0268a/validation.json)
measured all five initial prompts. Removing the unrelated text and adding the
checkout instruction saved 1,581–1,923 tokens per task. The exact indented edit
survived serialization, stop removal, action decoding and execution. All
[253 CPU regression tests passed](results/pipeline_regression/20261130T181536-b3d9333d/command-001.stdout.log).

The [first corrected pair](results/benchmark_local_15b_checkout_prompt_v1/development/tasks/pydicom__pydicom-1048/)
ran on the local 4090. Both patches were empty. Over 11 base requests the model
repeatedly produced malformed editor calls; over 10 LoRA requests it viewed the
correct directory first, then repeatedly used `pydicam` where the directory was
named `pydicom`. Both hit the loop detector. The official gold patch passed in
the same task image; the official grader recorded both empty predictions as
unresolved without running tests. Neither model was retried.
