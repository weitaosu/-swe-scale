# Development20: what changed between using the tools and repairing the software?

**The clearest effect of enabling LoRA was that the agents started changing the checkout. That improvement was much larger than the improvement in repair.** Across 60 base attempts there were no submitted patches. Across 60 matched LoRA attempts there were 29 patches, 21 containing package-source changes, and two verified repairs. The 7B adapter reached source code on more issues than the 3B adapter; each fixed one issue that the other missed.

[All 120 individual grades, costs and evidence paths][csv] · [20 issues side by side][matrix] · [Derived counts and paired task IDs](derived_metrics.json) · [Per-attempt file views, commands and outcomes](per_attempt_evidence.json)

## 1. Comparison and grading

The [frozen panel][manifest] contains 20 development issues from six repositories. Each issue received one Qwen2.5-Coder-Instruct trajectory for each size (1.5B, 3B, 7B) with its own trained adapter off and on. All six conditions used the corrected `tool-guide-v2` instructions, temperature 0, the same 30-step limit and an 8,192-token context. Comparisons below pair the *same issue* across conditions. The five anchors helped inform the rubric; the fifteen additions are reported separately. These are not results on the frozen 100-task final suite.

| Condition (20 issues each) | Nonempty patches | Patches with package source | Touched a source file in the reference fix | Officially resolved | Mean repair grade /100 |
|---|---:|---:|---:|---:|---:|
| 1.5B base | 0 | 0 | 0 | 0/20 | 0 |
| 1.5B LoRA | 6 | 5 | 3 | 0/20 | 0 |
| 3B base | 0 | 0 | 0 | 0/20 | 0 |
| 3B LoRA | 10 | 5 | 3 | 1/20 | 5 |
| 7B base | 0 | 0 | 0 | 0/20 | 0 |
| 7B LoRA | 13 | 11 | 8 | 1/20 | 5 |

The official verdict is binary. The separate repair grade measures the fraction of designated, initially broken behaviors that pass after the patch. Each named test gets equal weight; parameter variants share that test's weight. Regression cases are reported separately. The [official replay][replay] executed all 29 nonempty patches in Docker. The harness marked 91 empty predictions unresolved without rerunning their suites; their case outcomes come from matched, **executed** untouched controls. A [full-ID audit][raw-audit] checked 20 untouched, 20 reference-fix and 29 model-patch logs. This review also matched every saved patch hash, verdict and case outcome to that replay.

**Two attempts earned 100 and 118 earned zero.** Earlier whitespace-truncated pytest IDs concealed variants. Correcting them increased the panel to 80 calibrated target cases across 63 named tests and 1,322 regression cases per condition; [no repair grade or official verdict changed][correction]. The absence of intermediate model scores is informative: a [separate, deliberately incomplete Marshmallow fix][control] passed four of eight targets and earned 50/100. It is not one of the 120 attempts.

## 2. Where the attempts stopped making progress

The 60 adapter submissions fall into four mutually exclusive groups: **31 empty; eight changed only files outside the package-source category; 19 changed package source but remained unresolved; two repaired the issue.** Non-source files included reproduction scripts, sample DICOM files and an example. Some were useful for investigation, but none of those eight submissions changed the behavior under test.

Counting *issues* rather than submissions gives a different view: at least one adapter produced a patch on **18/20** issues, changed package source on **13/20**, touched a reference-fix source file on **9/20**, and repaired **2/20**. This last number combines different models after seeing their outcomes; it is not a 10% score for any single model. Of the 14 individual attempts that touched a reference-fix source file, **12 still scored zero**. Finding a plausible file and implementing the required behavior were separate obstacles.

The matched 3B–7B contrast shows exactly where size made a difference. They both edited source on four issues, **only 7B** did so on seven, **only 3B** on one, and neither did so on eight. The 7B repair, Astroid-1903, was among those seven additional source-edit issues. The 3B repair, pydicom-811, was on an issue where **both** edited the same line. In contrast, moving from 1.5B to 3B increased total patches from six to ten while leaving the number with source edits at five. Patch count alone gives a misleading impression of that comparison.

### Did the agent inspect the relevant code?

The editor successfully displayed the checkout root in **59/60 base and 59/60 adapter runs**. The prompt itself illustrated this action. A more discriminating measure is whether the editor displayed an existing package source file later changed by the reference fix, before the agent's first confirmed editor change to that same file:

| File-inspection or write evidence | 1.5B | 3B | 7B |
|---|---:|---:|---:|
| Base: viewed an existing reference file, eligible issues | 1/19 | 1/19 | 1/19 |
| LoRA: viewed an existing reference file, eligible issues | 6/19 | 8/19 | 11/19 |
| LoRA: confirmed editor writes inside checkout / all confirmed writes | 18/53 | 27/47 | 50/61 |

The file-view denominator is 19 because the pvlib-807 reference fix added its package source file. A “view” requires an observed successful editor response on the exact path; shell searches or other valid routes to a solution are not counted. Reference paths were used only after inference and earn no repair credit. The [per-attempt records](per_attempt_evidence.json) identify the paths and action IDs.

The identical base scores also hide distinct behavior. The 3B base produced **104 plain assistant messages** and 43 decoded tool calls. The 1.5B and 7B bases made **21 and 114 rejected editor creates**, respectively, without a named `file_text` argument. Of those 135 [matched raw completions][rejects], 50 mentioned `file_text`, but none supplied it as the named XML argument or JSON key. For these cases, the evidence supports an incorrectly formed call, rather than loss of correctly supplied text. No base run recorded a confirmed editor write.

## 3. What the agents' own checks established

The denominator here is the **21 attempts with a confirmed editor change to package source present in the submitted patch**. “Before” means before the first such source change; “after” means after the last. Recognized checks are observed test runners, named Python reproduction scripts or direct `sqlfluff lint` invocations, linked to shell observations. An identical command string can still run a modified script.

| Source-edit attempts | 1.5B LoRA (5) | 3B LoRA (5) | 7B LoRA (11) | All (21) |
|---|---:|---:|---:|---:|
| Checked before the first source change | 3 | 2 | 4 | 9 |
| Checked after the last source change | 5 | 3 | 7 | 15 |
| Checked on both sides | 3 | 1 | 1 | 5 |
| Ran the same command string on both sides | 2 | 1 | 1 | 4 |
| Had a zero-exit check after the edit | 2 | 2 | 4 | 8 |
| Resolved | 0 | 1 | 1 | 2 |

There were **111 named reproduction invocations** (35/36/40 by adapter size), seven direct project CLI checks, and no recognized pytest/unittest invocation by any agent. Two `create_dicom.py` calls generated a fixture and were excluded from verification. **Six of the eight attempts with a zero-exit post-edit check still failed the official repair tests.** Three comparisons explain why:

| Issue | What the trace or patch shows | What the independent grade shows |
|---|---|---|
| **pydicom-811: same line, different types** | [3B][dcm3] guarded a backward seek with `peek != b''`; [7B][dcm7] used `peek != ''`. An empty binary read returns `b''`. The [3B script][dcm3-agent] used `force=True` and caught exceptions: before and after the edit it exited zero, but the message changed from `Error reading file: [Errno 22] Invalid argument` to `File read successfully.` The [7B script][dcm7-agent] omitted `force=True`, caught a missing-header error and also exited zero. | The [3B target passed][dcm3-test], with 86/86 regression checks retained. The [7B target still failed on the seek][dcm7-test]. A zero-to-zero script accompanied a real fix; another zero exit accompanied a different error from the one being repaired. |
| **Astroid-983: the check itself changed** | In the [7B trajectory][a983-agent], action 7 ran a failing script; action 21 removed the `f()` call from its input. The final run of the same command (action 27) exited zero and printed a `FunctionDef`. The [submitted reproduction][a983-patch] inferred the definition rather than the call result. This was the **only source-edit episode** with the same command observed nonzero before the first source edit and zero after the last. | [All three repair targets still failed][a983-test]; one previously passing case also failed. The change in exit code cannot be attributed to repairing the original behavior. |
| **Astroid-1903: correct patch, weak self-check** | The [7B patch][a1903-patch] added `AttributeError` to the exceptions handled during Astroid string-format inference. Its script exercised plain Python and caught the exception itself; it did not call Astroid. The [trace][a1903-agent] then records six rejected replacements in the source file after the successful edit and a loop stop. | The exact `daniel_age` format case [failed untouched][a1903-before] and [passed after the model patch][a1903-test]; all 10 designated regression cases passed. The grader supplies evidence the script and stop reason could not. |

## 4. What zero grades conceal: collection and regressions

On **pvlib-807**, the 1.5B and 3B adapters each turned 12 tests that could not be collected into 12 tests that **ran and failed**. The [3B patch][pv807-patch] created an importable module with a placeholder multiplying two arrays, and its script printed an array. The [actual tests][pv807-test] called `latlon_to_xy`, `_compute_wavelet` and `wvm`, none of which the patch provided. The 7B attempt instead introduced a `NameError` loading the test environment. All three deserved zero repair credit, for measurably different reasons.

| Condition | Previously passing cases passed | Observed failed | Not observed | Applied patches with collection errors (attributable load errors) |
|---|---:|---:|---:|---:|
| Each base | 1,322 | 0 | 0 | No nonempty patches |
| 1.5B LoRA | 1,322 | 0 | 0 | 2 (0) |
| 3B LoRA | 1,295 | 27 | 0 | 1 (1) |
| 7B LoRA | 1,235 | 6 | 81 | 5 (3) |

The 3B adapter's **27 regression failures were all on Astroid-983** (414/441 retained). The 7B adapter had one failure on that same issue (440/441) and five on Marshmallow-1359. Its 81 missing observations were concentrated on two *different* patches: a syntax error on pvlib-1782 blocked 32, and an indentation error on PyVista-4417 blocked 49. [Task-level test logs and patches][regression-logs] distinguish those events from ordinary assertion failures and collection errors already present before a patch.

There is no unqualified “safer” ranking here. Among observed cases 7B passed **1,235/1,241 (99.5%)**, but it demonstrated preservation of **1,235/1,322 (93.4%)** of all calibrated cases. The 3B adapter demonstrated **1,295/1,322 (98.0%)** with complete observation. The 81 unknown outcomes are neither passes nor 81 confirmed failures. Also, 441 of the 1,322 cases come from Astroid-983: a case-weighted percentage and a task-weighted repair rate answer different questions.

## 5. Cost, stopping and task mix

| Condition | Mean generated tokens | Mean model calls | Mean generation / episode seconds | Peak GPU memory reserved (GiB) |
|---|---:|---:|---:|---:|
| 1.5B base | 814 | 6.05 | 28 / 82 | 3.20 |
| 1.5B LoRA | 2,172 | 21.00 | 120 / 184 | 3.20 |
| 3B base | 2,378 | 7.45 | 94 / 144 | 4.66 |
| 3B LoRA | 2,515 | 17.70 | 169 / 226 | 4.66 |
| 7B base | 1,470 | 10.30 | 56 / 106 | 10.69 |
| 7B LoRA | 2,620 | 19.30 | 152 / 211 | 10.69 |

The [server and run records][integrity] cover **1,636 completions and 239,360 generated tokens**. Episode wall times, summed, were 5.29 hours; they include runtime startup and tool execution. Peak memory is PyTorch reserved memory during generation. The 3B base and adapter used similar mean token totals but used them differently: **149 versus 354 model calls**, or roughly **319 versus 142 generated tokens per call**. The 3B base's 2,378-token mean also hides a 1,008-token median and a 14,706-token maximum. No attempt exhausted the 32,768-token *per-task* allowance. These timings describe the actual trajectories, not an isolated hardware throughput comparison.

| Stop reason | Empty patch | Other files only | Source, unresolved | Resolved | Total |
|---|---:|---:|---:|---:|---:|
| Loop | 81 | 4 | 13 | 1 | 99 |
| 30-turn limit | 10 | 4 | 2 | 0 | 16 |
| No agent error | 0 | 0 | 4 | 1 | 5 |

Loops frequently coincided with an empty submission, but four of the five runs without an agent error still failed to repair the issue. There is no comparison here that estimates what loop recovery or a higher budget would have changed.

**Cohorts.** No condition solved any of the five anchors. On the fifteen additions, 3B and 7B LoRA each scored **1/15**, mean **6.67/100**; all other conditions scored zero. Four anchors accounted for all 34 initially collection-blocked target cases. The other 46 calibrated cases across the panel failed as executed tests. Those different starting conditions matter when interpreting the split. Both repairs were on single-named-target issues: **2/42 attempts on seven such issues**, versus **0/78 on thirteen multi-target issues**, despite 13 source-edit submissions in the latter group. Target count alone is not a difficulty label.

**Repository mix.** Among adapters, all eight pvlib patches changed package source and none repaired an issue. SQLFluff saw five patches but only one package-source change, also with no repair. The same zero solve count therefore identifies different points of failure. Counts for [all six repositories](derived_metrics.json) retain their denominators; the panel has only two to four issues per repository.

## 6. Conclusions the experiment supports

1. **LoRA's most consistent gain across sizes was getting from repository access to a submitted source change.** Every adapter did that more often than its own base. There was a second substantial gap from editing to repair: only **2/21** source-edit attempts fixed a calibrated target. Among the 14 submissions that touched a reference-fix file, only the same two succeeded.
2. **7B showed wider source-file coverage; it did not establish higher repair accuracy than 3B.** Their paired score difference was **0 points**: one win each, eighteen ties. The descriptive paired-task bootstrap interval was **−15 to +15 points**; for either larger adapter versus its own base the difference was +5, interval 0 to +15. One trajectory per issue does not measure run-to-run variability, and 120 rows do not constitute 120 independent issues.
3. **The most informative verification evidence was whether the same behavior was exercised and the expected result changed.** In one successful repair both shell exits were zero; in one failed repair the exit changed from nonzero to zero after the probe changed. In another success, only the independent grader exercised the affected library. These examples explain why the benchmark should keep tool progress and repair evidence visible as separate measures.
4. **A constrained interpretation is stronger than a model ranking.** The adapters demonstrated two specific repairs with preserved designated regressions. The panel also documents incomplete implementations, wrong-type fixes, regressions, and loss of test coverage. It supports claims about those behaviors under this agent protocol, not a general 3B-versus-7B winner or an expected score on the final suite.

The [descriptive calculation](../derive.py) uses the frozen manifest and verified files; [run metadata](run.json) records its checksum. Existing grades, trajectories and loop handling were unchanged.

[csv]: ../../development20_run_analysis/20261202T051103-d6fd1aa5/episodes.csv
[matrix]: ../../development20_run_analysis/20261202T051103-d6fd1aa5/analysis.md#all-20-tasks-side-by-side
[manifest]: ../../../manifests/development20_v1.json
[replay]: ../../development20_official_replay/20261202T041147-522faf4a/validation.json
[raw-audit]: ../../development20_official_replay/20261202T041147-522faf4a/raw_case_audit.json
[correction]: ../../development20_regrade_validation/20261202T041115-7c67e8dd/report_check.json
[control]: ../../development20_official_partial_control/20261130T225032-c34f6bca/validation.json
[rejects]: ../../development20_run_analysis/20261202T051103-d6fd1aa5/rejected_creates.json
[dcm3]: ../../benchmark_grade/20261201T223006-73158505/predictions.jsonl
[dcm7]: ../../benchmark_grade/20261202T004421-72ea9a38/predictions.jsonl
[dcm3-agent]: ../../benchmark_agent/20261201T222717-b3eb7116/openhands/cs6158-local-development-dev/CodeActAgent/cs6158-Qwen2.5-Coder-3B-Instruct-lora_maxiter_30_N_cs6158-local/output.jsonl
[dcm7-agent]: ../../benchmark_agent/20261202T004153-2241218f/openhands/cs6158-local-development-dev/CodeActAgent/cs6158-Qwen2.5-Coder-7B-Instruct-lora_maxiter_30_N_cs6158-local/output.jsonl
[dcm3-test]: ../../development20_official_replay/20261202T041147-522faf4a/3B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-3B-Instruct-lora/pydicom__pydicom-811/test_output.txt
[dcm7-test]: ../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/pydicom__pydicom-811/test_output.txt
[a983-agent]: ../../benchmark_agent/20261202T010141-57fca48f/openhands/cs6158-local-development-dev/CodeActAgent/cs6158-Qwen2.5-Coder-7B-Instruct-lora_maxiter_30_N_cs6158-local/output.jsonl
[a983-patch]: ../../benchmark_grade/20261202T010622-b6972670/predictions.jsonl
[a983-test]: ../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/pylint-dev__astroid-983/test_output.txt
[a1903-patch]: ../../benchmark_grade/20261202T005917-d854a4c6/predictions.jsonl
[a1903-agent]: ../../benchmark_agent/20261202T005604-88002107/openhands/cs6158-local-development-dev/CodeActAgent/cs6158-Qwen2.5-Coder-7B-Instruct-lora_maxiter_30_N_cs6158-local/output.jsonl
[a1903-before]: ../../partial_control/20261130T224929-fdbc4cae/logs/evaluation/20261130T224929-fdbc4cae/untouched/pylint-dev__astroid-1903/test_output.txt
[a1903-test]: ../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/pylint-dev__astroid-1903/test_output.txt
[pv807-patch]: ../../benchmark_grade/20261201T211951-4170bf2b/predictions.jsonl
[pv807-test]: ../../development20_official_replay/20261202T041147-522faf4a/3B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-3B-Instruct-lora/pvlib__pvlib-python-807/test_output.txt
[regression-logs]: ../../development20_run_analysis/20261202T051103-d6fd1aa5/analysis.md#repairs-regressions-and-collection
[integrity]: ../../final_inference_integrity/20261202T021336-8254b33c/verified.json
