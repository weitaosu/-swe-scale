# Results: 20 matched issues, three model sizes, base and LoRA

**2 of 120 real attempts resolved their issue.** 2 earned 100/100, 118 earned zero and 0 earned partial repair credit. A task's grade is the percentage of calibrated target behaviors fixed, with equal weight per named test and equal weight per parameter within that test.

[120 individual grades and metrics](episodes.csv) · [Case and event evidence](../../development_partial_report/20261202T041123-e14dd7f2/episodes.json) · [Official replay](../../development20_official_replay/20261202T041147-522faf4a/validation.json)

The pinned grader ran 29 saved patches in Docker. For the 91 empty predictions it returned unresolved; their case outcomes come from executed untouched controls. A second check matched full case IDs, statuses and module collection errors against [20 untouched, 20 gold and 29 patched logs](../../development20_official_replay/20261202T041147-522faf4a/raw_case_audit.json). No model outputs were regenerated.

Resolving whitespace-truncated pytest IDs changed the target count from 77 to **80** across 63 named tests, and the count of designated regression cases from 1,290 to **1,322** per condition. Both counts use the same 20 tasks. Only targets that failed or were collection-blocked before the gold fix qualify.

| Condition | Resolved /20 | Repair /100 | Patches | Package edits | Touched reference package file | Loops | Turn limit | No agent error |
|---|---|---|---|---|---|---|---|---|
| 1.5B base | 0/20 | 0.0 | 0 | 0 | 0 | 20 | 0 | 0 |
| 1.5B adapter | 0/20 | 0.0 | 6 | 5 | 3 | 13 | 6 | 1 |
| 3B base | 0/20 | 0.0 | 0 | 0 | 0 | 19 | 1 | 0 |
| 3B adapter | 1/20 | 5.0 | 10 | 5 | 3 | 13 | 5 | 2 |
| 7B base | 0/20 | 0.0 | 0 | 0 | 0 | 19 | 1 | 0 |
| 7B adapter | 1/20 | 5.0 | 13 | 11 | 8 | 15 | 3 | 2 |

Package edits are unique episodes, classified by path. Reference-file overlap is a post-inference diagnostic. [What the successful and unsuccessful patches did on the same issues](../../../docs/development20.md#what-the-paired-runs-showed).

## Tool use and verification

The same zero grade hides different behavior. The 3B base produced 104 plain assistant messages. The 1.5B and 7B bases made 21 and 114 `create` calls with no decoded file content. Of [135 rejected creates traced to the original server text](rejected_creates.json), 50 mentioned `file_text`, and 0 contained the named XML argument or JSON key.

| Condition | Decoded calls | Malformed tool observations | Rejected editor calls | Plain messages | Repo / all confirmed editor writes | Named script invocations (episodes) | Project CLI invocations | Suite commands | Checked after source edit / observable | Exit zero after edit |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.5B base | 115 | 2 | 67 | 4 | 0/0 | 0 (0) | 0 | 0 | N/A | N/A |
| 1.5B adapter | 419 | 0 | 96 | 1 | 18/53 | 35 (11) | 0 | 0 | 5/5 | 2 |
| 3B base | 43 | 2 | 8 | 104 | 0/0 | 0 (0) | 0 | 0 | N/A | N/A |
| 3B adapter | 350 | 1 | 113 | 3 | 27/47 | 36 (14) | 0 | 0 | 3/5 | 2 |
| 7B base | 166 | 39 | 122 | 1 | 0/0 | 0 (0) | 0 | 0 | N/A | N/A |
| 7B adapter | 382 | 0 | 75 | 4 | 50/61 | 40 (14) | 7 | 0 | 7/11 | 4 |

A check is an observed command, not a statement of intent: a named reproduction, pytest/unittest runner, or direct project CLI (`sqlfluff lint`). Timing is relative to the last confirmed editor change to a package file present in the submitted patch. Shell writes are not inferred. Exit zero is the shell command's status. Other direct Python scripts, including fixture creation, are recorded separately.

Of 21 attempts with a confirmed edit to submitted package source, 15 ran a recognized check afterward. 8 had a zero exit code; 2 of those passed the official repair tests.

## Cost and effects on existing behavior

| Condition | Mean tokens | Mean model calls | Mean generation s | Mean episode s | Peak reserved GiB | Pass / fail / not observed (regression cases) | Collection errors (patch-attributable load errors) |
|---|---|---|---|---|---|---|---|
| 1.5B base | 814 | 6.0 | 28.2 | 81.7 | 3.20 | 1322 / 0 / 0 | 0 (0) |
| 1.5B adapter | 2172 | 21.0 | 119.9 | 184.0 | 3.20 | 1322 / 0 / 0 | 2 (0) |
| 3B base | 2378 | 7.5 | 94.0 | 143.6 | 4.66 | 1322 / 0 / 0 | 0 (0) |
| 3B adapter | 2515 | 17.7 | 169.2 | 226.4 | 4.66 | 1295 / 27 / 0 | 1 (1) |
| 7B base | 1470 | 10.3 | 56.2 | 105.6 | 10.69 | 1322 / 0 / 0 | 0 (0) |
| 7B adapter | 2620 | 19.3 | 151.9 | 210.9 | 10.69 | 1235 / 6 / 81 | 5 (3) |

Generation seconds and peak PyTorch reserved memory come from 1,636 actual GPU completions. Episode wall time includes tools and runtime startup. Case totals weight parameter variants individually for this diagnostic only. An empty patch inherits the executed untouched checkout; unobserved checks are not recorded as failures. Collection errors can persist from the baseline.

## Repairs, regressions and collection

- **1.5B adapter, pvlib__pvlib-python-807:** 12 previously collection-blocked targets ran but failed. [Test output](../../development20_official_replay/20261202T041147-522faf4a/1.5B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-1.5B-Instruct-lora/pvlib__pvlib-python-807/test_output.txt) · [Patch](../../benchmark_grade/20261201T194809-fd71fd4a/predictions.jsonl)
- **3B adapter, pvlib__pvlib-python-807:** 12 previously collection-blocked targets ran but failed. [Test output](../../development20_official_replay/20261202T041147-522faf4a/3B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-3B-Instruct-lora/pvlib__pvlib-python-807/test_output.txt) · [Patch](../../benchmark_grade/20261201T211951-4170bf2b/predictions.jsonl)
- **3B adapter, pylint-dev__astroid-1741:** the test process reported a load error attributable to the patch. [Test output](../../development20_official_replay/20261202T041147-522faf4a/3B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-3B-Instruct-lora/pylint-dev__astroid-1741/test_output.txt) · [Patch](../../benchmark_grade/20261201T214924-2f4ea667/predictions.jsonl)
- **3B adapter, pydicom__pydicom-811:** officially resolved; 1/1 targets and 86/86 regression checks passed. [Test output](../../development20_official_replay/20261202T041147-522faf4a/3B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-3B-Instruct-lora/pydicom__pydicom-811/test_output.txt) · [Patch](../../benchmark_grade/20261201T223006-73158505/predictions.jsonl)
- **3B adapter, pylint-dev__astroid-983:** 27 previously passing cases failed. [Test output](../../development20_official_replay/20261202T041147-522faf4a/3B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-3B-Instruct-lora/pylint-dev__astroid-983/test_output.txt) · [Patch](../../benchmark_grade/20261201T225304-86e120b2/predictions.jsonl)
- **7B adapter, pvlib__pvlib-python-807:** the test process reported a load error attributable to the patch. [Test output](../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/pvlib__pvlib-python-807/test_output.txt) · [Patch](../../benchmark_grade/20261201T234941-a1d548ad/predictions.jsonl)
- **7B adapter, marshmallow-code__marshmallow-1359:** 5 previously passing cases failed. [Test output](../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/marshmallow-code__marshmallow-1359/test_output.txt) · [Patch](../../benchmark_grade/20261202T002207-10b65517/predictions.jsonl)
- **7B adapter, pvlib__pvlib-python-1782:** 32 previously passing cases not observed; the test process reported a load error attributable to the patch. [Test output](../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/pvlib__pvlib-python-1782/test_output.txt) · [Patch](../../benchmark_grade/20261202T003416-daf30b25/predictions.jsonl)
- **7B adapter, pylint-dev__astroid-1903:** officially resolved; 1/1 targets and 10/10 regression checks passed. [Test output](../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/pylint-dev__astroid-1903/test_output.txt) · [Patch](../../benchmark_grade/20261202T005917-d854a4c6/predictions.jsonl)
- **7B adapter, pylint-dev__astroid-983:** 1 previously passing case failed. [Test output](../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/pylint-dev__astroid-983/test_output.txt) · [Patch](../../benchmark_grade/20261202T010622-b6972670/predictions.jsonl)
- **7B adapter, pyvista__pyvista-4417:** 49 previously passing cases not observed; the test process reported a load error attributable to the patch. [Test output](../../development20_official_replay/20261202T041147-522faf4a/7B-adapter/logs/evaluation/20261202T041147-522faf4a/cs6158-Qwen2.5-Coder-7B-Instruct-lora/pyvista__pyvista-4417/test_output.txt) · [Patch](../../benchmark_grade/20261202T011401-be48080b/predictions.jsonl)

## Five anchors and fifteen additions

| Condition | Anchors: resolved | Patches | Mean grade | Additions: resolved | Patches | Mean grade |
|---|---|---|---|---|---|---|
| 1.5B base | 0/5 | 0 | 0.00 | 0/15 | 0 | 0.00 |
| 1.5B adapter | 0/5 | 3 | 0.00 | 0/15 | 3 | 0.00 |
| 3B base | 0/5 | 0 | 0.00 | 0/15 | 0 | 0.00 |
| 3B adapter | 0/5 | 3 | 0.00 | 1/15 | 7 | 6.67 |
| 7B base | 0/5 | 0 | 0.00 | 0/15 | 0 | 0.00 |
| 7B adapter | 0/5 | 4 | 0.00 | 1/15 | 9 | 6.67 |

## All 20 tasks side by side

Each cell gives the repair grade /100 and what was submitted: empty, package source, or other files only.

| Issue | 1.5B base | 1.5B adapter | 3B base | 3B adapter | 7B base | 7B adapter |
|---|---|---|---|---|---|---|
| pvlib__pvlib-python-807 | 0 · empty | 0 · source | 0 · empty | 0 · source | 0 · empty | 0 · source |
| pydicom__pydicom-1048 | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · source |
| sqlfluff__sqlfluff-2907 | 0 · empty | 0 · empty | 0 · empty | 0 · other | 0 · empty | 0 · source |
| pylint-dev__astroid-1741 | 0 · empty | 0 · source | 0 · empty | 0 · source | 0 · empty | 0 · source |
| pvlib__pvlib-python-1048 | 0 · empty | 0 · source | 0 · empty | 0 · empty | 0 · empty | 0 · empty |
| marshmallow-code__marshmallow-1359 | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · source |
| marshmallow-code__marshmallow-1229 | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · empty |
| pvlib__pvlib-python-1782 | 0 · empty | 0 · source | 0 · empty | 0 · empty | 0 · empty | 0 · source |
| pvlib__pvlib-python-1739 | 0 · empty | 0 · source | 0 · empty | 0 · empty | 0 · empty | 0 · source |
| pydicom__pydicom-811 | 0 · empty | 0 · empty | 0 · empty | 100 · source | 0 · empty | 0 · source |
| pydicom__pydicom-1033 | 0 · empty | 0 · empty | 0 · empty | 0 · other | 0 · empty | 0 · empty |
| pydicom__pydicom-938 | 0 · empty | 0 · empty | 0 · empty | 0 · other | 0 · empty | 0 · other |
| pylint-dev__astroid-1903 | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 100 · source |
| pylint-dev__astroid-983 | 0 · empty | 0 · empty | 0 · empty | 0 · source | 0 · empty | 0 · source |
| pyvista__pyvista-4417 | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · source |
| pyvista__pyvista-4406 | 0 · empty | 0 · empty | 0 · empty | 0 · source | 0 · empty | 0 · empty |
| pyvista__pyvista-4329 | 0 · empty | 0 · other | 0 · empty | 0 · empty | 0 · empty | 0 · empty |
| sqlfluff__sqlfluff-4151 | 0 · empty | 0 · empty | 0 · empty | 0 · other | 0 · empty | 0 · empty |
| sqlfluff__sqlfluff-2625 | 0 · empty | 0 · empty | 0 · empty | 0 · other | 0 · empty | 0 · other |
| sqlfluff__sqlfluff-4997 | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · empty | 0 · empty |

## Paired comparisons

- 1.5B adapter minus 1.5B base: win/tie/loss 0/20/0; mean grade difference +0 points (descriptive paired bootstrap 95% interval [0, 0]).
- 3B adapter minus 3B base: win/tie/loss 1/19/0; mean grade difference +5 points (descriptive paired bootstrap 95% interval [0, 15]).
- 7B adapter minus 7B base: win/tie/loss 1/19/0; mean grade difference +5 points (descriptive paired bootstrap 95% interval [0, 15]).
- 3B base minus 1.5B base: win/tie/loss 0/20/0; mean grade difference +0 points (descriptive paired bootstrap 95% interval [0, 0]).
- 3B adapter minus 1.5B adapter: win/tie/loss 1/19/0; mean grade difference +5 points (descriptive paired bootstrap 95% interval [0, 15]).
- 7B base minus 1.5B base: win/tie/loss 0/20/0; mean grade difference +0 points (descriptive paired bootstrap 95% interval [0, 0]).
- 7B adapter minus 1.5B adapter: win/tie/loss 1/19/0; mean grade difference +5 points (descriptive paired bootstrap 95% interval [0, 15]).
- 7B base minus 3B base: win/tie/loss 0/20/0; mean grade difference +0 points (descriptive paired bootstrap 95% interval [0, 0]).
- 7B adapter minus 3B adapter: win/tie/loss 1/18/1; mean grade difference +0 points (descriptive paired bootstrap 95% interval [-15, 15]).

[All cohort contrasts, completeness checks and diagnostic averages](../../development_partial_report/20261202T041123-e14dd7f2/summary.json). There is one trajectory per task and condition. The intervals resample paired development tasks; they do not measure run-to-run variability or establish a ranking on the untouched final suite.
