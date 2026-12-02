# Development20 v1

The corrected `tool-guide-v2` panel compares Qwen2.5-Coder 1.5B, 3B and 7B,
each with its final trained LoRA off/on: **120 attempts on the same 20 issues
across six repositories**. The [manifest](../manifests/development20_v1.json)
separates the five historical anchors that informed rubric design from the
fifteen additions. Report the additions independently as well as the combined
panel. The earlier two-size protocol reused its original anchor episodes and is
reported separately. The 100-task final suite is untouched.

[Six-condition analysis and 20-task comparison](../results/development20_run_analysis/20261202T051103-d6fd1aa5/analysis.md) ·
[120 individual grades, behaviors and evidence paths](../results/development20_run_analysis/20261202T051103-d6fd1aa5/episodes.csv) ·
[Exact target transitions, regression cases and action IDs](../results/development_partial_report/20261202T041123-e14dd7f2/episodes.json) ·
[Official replay and raw-log coverage](../results/development20_official_replay/20261202T041147-522faf4a/validation.json).

The additions were stratified by reference non-test Python change size:
localized = one file and ≤20 added/deleted lines; intermediate = at most two
files and ≤80 lines; broader = remaining changes. These are scope proxies, not
difficulty labels. Including the anchors the split is 7/7/6. Selection included
both single- and multiple-target issues, with seed `6158` for ties. All 15
additions have regression checks. The regression suite checks for overlaps with
Verified and known training/validation tasks. Reference information stays in
the grader, not in prompts.

## Scoring

* **Official resolved** is read from the original grader. **Functional grade**
  counts only designated targets demonstrated broken on the untouched checkout
  and passing on the reference fix. A pytest module collection error qualifies
  cases in that module as collection-blocked, explicitly labelled; other tests
  not reached are not assumed broken. Cases are grouped by pytest identifier
  before `[`; each named test counts equally, and parameter variants within
  each test count equally. This is a reproducible proxy for behavior. The
  0–100 grade is the mean of these fractions; raw denominators are recorded.
* Baseline-passing, gold-passing designated regression checks are reported
  separately by observed status. Missing, skipped, error and failed statuses
  are not successful repairs. If there are no calibrated regression checks,
  retention is `null`. An empty prediction earns zero demonstrated repair;
  the unchanged tree's outcomes are inferred from the executed baseline and
  explicitly marked as such. A blocked run remains incomplete.
* `marshmallow-1359` explicitly requires List and Tuple, combined by the
  official test into one assertion sequence. Two independent private checks
  exercise those requirements. Supplemental results are separate from both
  the official verdict and the primary functional grade. No checks are added
  after inspecting new model outputs. A List-only control earned 50/100 in
  the real task container.
* Episode records include patch paths, a package-source vs reproduction/test
  path heuristic, apply/collection evidence, malformed tool observations,
  decoded actions, confirmed in-repo **editor** writes and first such turn,
  observed test-runner commands, elapsed episode time, generated tokens and
  stop reason. Shell writes are not guessed from chat text. These diagnostics
  award no correctness points. An exact frozen-budget error backed by the token
  ledger is an agent stop; unrelated API failures remain incomplete.
* Paired contrasts use only the same tasks in both conditions. Each task has
  equal weight. Win/tie/loss counts, mean differences and descriptive paired
  bootstrap intervals are reported for both resolution (0–1 scale) and
  functional grade (0–100). Check the completeness flag and missing IDs before
  interpreting any mean; uncertainty from 5 or 15 tasks is substantial.
* Reporting also records direct `python test_*.py` and `python repro*.py`
  commands with matching shell observations, separately from test runners.
  The exit code belongs to the submitted shell command (which can include
  `cd DIR &&`); a successful reproduction script does not establish a repair.
* `full-pytest-ids-v2` expands whitespace-truncated IDs using the executed
  gold pytest summary. The untouched and prediction logs must identify each
  variant separately. Among seven Astroid variants with the same prefix, only
  the `daniel_age` attribute case failed untouched. On SQLFluff-4997 the fixed
  denominator is six target variants across two named tests, previously three
  variants. Across the panel this corrects 77 calibrated targets to 80 and
  1,290 regression checks to 1,322 per condition. [All 120 primary grades and
  official verdicts were unchanged](../results/development20_regrade_validation/20261202T041115-7c67e8dd/report_check.json).
  The control rubric hash remains the identity of the stored executions;
  report metadata also identifies the scoring revision and diagnostic code hashes.
* The `traits` fields pair each editor action with its observation. A rejected
  call, a successful write outside the checkout, an undo, and an edit appearing
  in the submitted source patch are distinct. A post-edit check must occur
  after the last confirmed editor change to package source in that patch.
  The field is `null` without a qualifying edit and `[]` if there was an edit
  but no subsequent recognized command. Reproduction scripts, pytest/unittest,
  `sqlfluff lint`, and other Python scripts are recorded separately. For example,
  the two `create_dicom.py` invocations on pydicom-1033 created a fixture and
  do not qualify as verification. Reference-file overlap is a diagnostic only.

## What the paired runs showed

* **pydicom-811:** The [3B LoRA patch](../results/benchmark_grade/20261201T223006-73158505/predictions.jsonl)
  guards a backward seek with `peek != b''`. Its reproduction called
  `dcmread(..., force=True)` on an empty file. Both executions exited zero
  because the script caught exceptions, but the observed message changed from
  `Error reading file: [Errno 22] Invalid argument` to `File read successfully.`
  The target and all 86 calibrated regression cases passed. The
  [7B LoRA patch](../results/benchmark_grade/20261202T004421-72ea9a38/predictions.jsonl)
  edited the same line but compared the bytes to `''` (text), leaving the
  failing seek reachable. Its script also exited zero while reporting a
  missing DICOM header. Its official target still failed.
* **Astroid-1903:** The [7B LoRA patch](../results/benchmark_grade/20261202T005917-d854a4c6/predictions.jsonl)
  caught `AttributeError` during string-format inference. Its own script
  exercised plain Python and caught the exception itself. The evidence of
  repair is the previously failing attribute-format case passing in Astroid,
  with 10/10 designated regression cases retained. This episode stopped in
  a loop despite solving the issue. Across all conditions there were 99 loop
  stops, 16 turn-limit stops and five episodes with no agent error.
* **Collection versus repair:** On pvlib-807 the 1.5B and 3B adapters both made
  all 12 collection-blocked targets runnable, but every target then failed.
  The 7B adapter instead introduced a `NameError` while loading `conftest.py`.
  On pvlib-1782 and PyVista-4417 the 7B patch load errors left 32 and 49
  previously passing cases unobserved. Its six observed regression failures
  were on *other* runs: five on Marshmallow-1359 and one on Astroid-983.
  The 3B adapter broke 27 previously passing cases on Astroid-983.
* **Where the agent got to:** All 60 base predictions were empty. 3B base
  emitted 104 plain assistant messages; 1.5B and 7B base made 21 and 114
  rejected creates missing `file_text`. The [matched original responses](../results/development20_run_analysis/20261202T051103-d6fd1aa5/rejected_creates.json)
  contain no correctly named content argument for those calls. The adapters
  submitted 6, 10 and 13 patches, of which 5, 5 and 11 edited package
  source. Of those 21 source-edit episodes, 15 ran a subsequent recognized
  check, eight got a zero exit code and only two repaired the target.
  No agent invoked a recognized test runner. The official grader did run tests.
* **Partial credit:** 118 real attempts earned zero, and two earned 100. A
  [separately executed Marshmallow-1229 control](../results/development20_official_partial_control/20261130T225032-c34f6bca/validation.json)
  fixed four of eight target variants, earning 50/100 while officially
  unresolved. That control is excluded from every model count. Both real
  repairs were among the fifteen additions. Comparing 7B with 3B LoRA gives
  one win, eighteen ties and one loss. One attempt per issue and condition
  does not establish a size ranking.

## Running locally

Use WSL, the existing audited physical Docker storage baseline, and project
environments. CPU preparation is model-independent. Where available, the driver
reuses the original five anchors' preparations and the 15 additions' staging
records from `results/partial_v1_15b`. If a source record is missing, it runs
preparation in the new study. In either case a matched untouched and gold
calibration is required before starting inference.

For batches, give `--instance-id` explicitly. Preserve and diagnose preparation
failures before inference. Do not substitute easier tasks. To backfill an anchor,
run `scripts/partial_report.py calibrate --prepared PATH_TO_PREPARED_JSON` under
`.envs/eval/bin/python`; both saved model sizes can share calibration when their
gold run and image match. A prior executed baseline may be supplied using
`--baseline PATH_TO_OBSERVED_JSON`. Gold and blank controls alone are insufficient.

```bash
CUDA_VISIBLE_DEVICES=0 .envs/eval/bin/python scripts/run_development20.py --size 15b
.envs/eval/bin/python scripts/partial_report.py report --tool-guide-v2
.envs/eval/bin/python scripts/replay_development_grades.py --report "$REPORT"
.envs/eval/bin/python scripts/analyze_development20.py --report "$REPORT" --replay "$REPLAY"
```

`REPORT` is the directory printed by `partial_report.py` (`Run log:`);
`REPLAY` is the directory printed by the replay script. The replay runs the
pinned official grader on saved predictions and independently looks up the
reported cases in full raw test output. The analysis joins those results to
the saved trajectories and model-server completion events.

The local driver supports repeatable `--size 15b|3b|7b` and `--instance-id ID`.
For the larger models, `--size 3b --size 7b` runs them sequentially. Each uses
its final trained adapter and a separate study and token ledger; the tool-guide
report includes 7B once its study is initialized.
The new protocol includes a read-only XML call example for the actual checkout
and actionable feedback on invalid editor calls. It uses the same instructions
for base and adapter, and does not infer missing paths, commands or edits.
It calibrates available preparations, validates reusable images, starts an owned
paired local server, and runs prediction and official grading sequentially.
The separate model states are `results/partial_eval_tool_guide_v2_15b`,
`results/partial_eval_tool_guide_v2_3b` and `results/partial_eval_tool_guide_v2_7b`.
All 20 tasks, including the five
anchors, require new episodes for a full comparison under changed instructions.
Prepared task images and matched controls can be reused. To backfill the
historical comparison only, use `scripts/partial_report.py report` without
`--tool-guide-v2`; it reads the original anchor and `partial_eval_v1_*` states.
The report checks each worker's saved image mapping against its own
preparation. The historical pvlib-1048 worker selected a legacy runtime
override; those attempts are incomplete even though the grader produced a
verdict. The corrected override points to the validated prepared runtime.
Preflight now resolves the current image names before inference to catch
stale overrides and moved tags. On resume, a recorded interruption is
preserved; its unattempted partner may still run. Saved predictions can be
graded without starting a model server.
Completed episodes are skipped; interrupted
episodes are preserved. `results/development_partial_report/<run>/episodes.json`
contains one slot per task/condition, including missing entries;
`summary.json` contains `anchors5`, `new15` and `all20`. CPU reporting does not
regenerate predictions. Nonempty supplemental patches may require CPU Docker
grading. Preserve referenced controls and logs alongside any published report.
