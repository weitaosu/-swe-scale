# Local frozen-five paired 1.5B results

Exact final NERSC LoRA: `bb291c3a3fbbabaeba7e8f862f58a5865937738b1b97324a9a82c49225acdf2f`. The two previously completed pvlib-807 episodes were retained; eight new episodes completed the comparison. No inference retries or ledger resets.

| Task | Base resolved | LoRA resolved | Base patch characters | LoRA patch characters |
| --- | ---: | ---: | ---: | ---: |
| pvlib__pvlib-python-807 | 0 | 0 | 0 | 0 |
| pydicom__pydicom-1048 | 0 | 0 | 0 | 0 |
| sqlfluff__sqlfluff-2907 | 0 | 0 | 388243 | 387978 |
| pylint-dev__astroid-1741 | 0 | 0 | 0 | 0 |
| pvlib__pvlib-python-1048 | 0 | 0 | 0 | 0 |

All five gold reference controls passed. All ten agent episodes were graded. 158 recorded completion requests were checked against the context limit and recent compact observation retention. Reported API errors: 0.

## Recorded behavior

| Task / condition | Requests | Editor commands | Agent outcome |
| --- | ---: | --- | --- |
| pvlib__pvlib-python-807 / base | 7 | create: 1, str_replace: 5 | Agent got stuck in a loop |
| pvlib__pvlib-python-807 / adapter | 30 | view: 29 | Agent reached maximum iteration in headless mode. Current iteration: 30.00, max iteration: 30.00 |
| pydicom__pydicom-1048 / base | 6 | create: 5, undo_edit: 1 | Agent got stuck in a loop |
| pydicom__pydicom-1048 / adapter | 30 | view: 29 | Agent reached maximum iteration in headless mode. Current iteration: 30.00, max iteration: 30.00 |
| sqlfluff__sqlfluff-2907 / base | 30 | str_replace: 7, create: 11 | Agent reached maximum iteration in headless mode. Current iteration: 30.00, max iteration: 30.00 |
| sqlfluff__sqlfluff-2907 / adapter | 7 | view: 7 | Agent got stuck in a loop |
| pylint-dev__astroid-1741 / base | 6 | view: 6 | Agent got stuck in a loop |
| pylint-dev__astroid-1741 / adapter | 10 | view: 10 | Agent got stuck in a loop |
| pvlib__pvlib-python-1048 / base | 2 | create: 1 | finished |
| pvlib__pvlib-python-1048 / adapter | 30 | view: 29 | Agent reached maximum iteration in headless mode. Current iteration: 30.00, max iteration: 30.00 |

Pydicom required a dependency-only pytest 7.4.4 image repair after its original gold control failed. SQLFluff required a build from its pinned task Dockerfile after the published registry image was unavailable. Original failure evidence and passing controls are preserved.

SQLFluff predictions also include 2,532 inherited executable-bit changes already present in the image checkout. These are patch-export contamination, not 2,532 model edits; the content-hunk files and baseline counts are recorded separately in validation.json. Predictions and official scores were left unchanged.

Across five tasks, the LoRA emitted 104 editor view calls and no editor create/replace/insert calls. Valid directory and file views worked, but it also repeated invalid requests: a pydicam repository-path typo, directory view ranges, and guessed nonexistent source paths. The base model produced only one in-checkout content change across the five predictions: a SQLFluff reproduction file temp.sql, without a source fix. The eight non-SQLFluff predictions were empty. This is a concrete action-selection failure pattern; its training/prompting cause has not been established.

These checks distinguish observed execution failures from unsuccessful model actions. They do not prove the entire training and evaluation system is free of defects. Zero resolved tasks alone cannot identify the cause. See validation.json for every task, image identity, grader, tool error, repeated response, and per-request context audit.
