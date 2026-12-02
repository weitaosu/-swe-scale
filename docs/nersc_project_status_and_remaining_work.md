# NERSC Project Status and Remaining Work

Qwen QLoRA training and SWE agent evaluation

Evidence snapshot 24 November 2026 at 0316 UTC

Training and matched validation are finished for the 1.5B, 3B and 7B models. The main unfinished work is the agent benchmark: determining whether each model can fix repository issues. Storage headroom is the immediate obstacle to preparing more task environments.

The uploaded snapshot does not establish which NERSC jobs are running now or whether the proposed HPSS transfer has since completed. Later work should be recorded separately rather than inferred from old process or allocation records.

## Completed training and validation

All three models completed three epochs and 150 optimizer steps using 400 retained training histories, 43 validation histories and an effective batch size of eight. Training used a 32768 token context. The 43 validation histories cover 25 distinct issues; seven of the original 50 validation histories were excluded by the context rule.

| Model | Base loss | LoRA loss | Reduction |
| --- | --- | --- | --- |
| 1.5B | 0.683364 | 0.446510 | 34.66% |
| 3B | 0.585693 | 0.408810 | 30.20% |
| 7B | 0.547683 | 0.372860 | 31.92% |

Each matched comparison passed. These cross entropy results show improved prediction of held out assistant responses. The validation set also selected the best checkpoints, so these measurements do not establish SWE bench issue resolution performance. Histories from repeated issues are not independent issue outcomes.

The earlier 7B validation exception was resolved. Its two GPU training evaluation and single GPU comparison used different averaging procedures. Reconstructing the original reduction reproduced the recorded value to approximately 0.00000004. Additional training is not needed to address that discrepancy.

### What inference has established

Manual prompts confirmed that the base and adapter models can generate responses. Some interval merging tests and explanations were incorrect, so these examples are sanity checks rather than evidence of coding improvement. The next substantive computation is agent evaluation, not additional epochs.

## Benchmark workflow and recorded progress

The benchmark combines a CPU environment for repository tools and grading with a GPU server for model generation. The API connects the components when they run on separate NERSC nodes.

| Stage | Resource | Purpose |
| --- | --- | --- |
| Prepare | CPU | Pull or build task images, run gold controls and verify agent tools. |
| Predict | CPU and GPU | The CPU agent inspects and edits the repository while requesting responses from the GPU model server. |
| Grade | CPU | Apply the saved patch and run the official issue tests. |
| Summarize | CPU | Combine completed base and LoRA outcomes using the frozen denominator. |

Each task has one original base model episode and one LoRA episode. Both use the same limits: 8192 total context tokens, up to 2048 output tokens per request, 30 agent steps, 30 minutes and 32768 generated tokens per episode. The explicit history window policy manages growing conversations. This 8K agent protocol is separate from 32K training and must remain consistent across models and conditions.

### Five development tasks per model

| Task | Environment | Base | LoRA |
| --- | --- | --- | --- |
| pvlib python 807 | Prepared | Graded<br>Unresolved | Graded<br>Unresolved |
| pydicom 1048 | Prepared | Not run | Not run |
| SQLFluff 2907 | Not established | Not run | Not run |
| Astroid 1741 | Not established | Not run | Not run |
| pvlib python 1048 | Not established | Not run | Not run |

The 1.5B study has two of ten episodes graded, with eight remaining. No 3B or 7B agent episodes were included in the upload, leaving ten development episodes for each. Across all sizes, two of thirty development episodes are graded and twenty eight remain.

On the first pvlib task, the base model looped and produced an empty patch. The adapter reached the step limit and produced a placeholder implementation that did not resolve the issue. These are recorded model outcomes and should not be silently resampled. The full comparison remains incomplete.

## Challenges addressed during implementation

The project record describes 33 challenges with their symptoms, causes, fixes and acceptance evidence. The groups below explain the main work that made the present pipeline possible. Local compatibility checks and real NERSC task execution remain separate forms of evidence.

| Area | Problems addressed |
| --- | --- |
| Training memory | Long context backward OOMs, large output projections, MLP activation memory and allocator pressure. Chunked loss and MLP processing reduced memory requirements. |
| Distributed training | Rank specific failures that surfaced as NCCL timeouts. Two 40 GB GPUs do not provide a single shared 80 GB memory pool. |
| Checkpoints | Complete optimizer, scheduler and RNG resume; interruption recovery; final adapter production. |
| Validation | Fresh reload precision consistency and the original two GPU versus single GPU loss reduction. |
| Container networking | Netavark iptables errors and Pasta startup failures, followed by working Slirp networking. |
| Container compatibility | Unmapped archive ownership, Buildah temporary directory permissions and Podman mistaken for an outdated Docker version. |
| Task identity | Missing grading metadata sidecars, registry qualification and equivalent image IDs with different formatting. |
| Historical dependencies | NumPy incompatibility for pvlib and pytest incompatibility for pydicom, repaired in recorded derivative images with passing gold controls. |
| Runtime preparation | Equivalent repository trees with different HEAD commits; checkout and tool execution checks. |
| Agent serving | Context overflow, excessive retries, persistent token budgets and CPU to GPU tunnels. |
| Operations | Slurm submission limits, expiring allocations, misleading progress counters and an outdated system Python interpreter. |
| Reproducibility | Git clone versus scratch execution bundle, checked source installation and exporting actual result records. |

Real NERSC gold and runtime preparation succeeded for pvlib 807 and pydicom 1048. A passing general compatibility test does not establish that every frozen task environment works. The latest recorded CPU regression passed 91 tests; that count is not a benchmark success count.

## Immediate storage issue and next actions

### Storage headroom

The last storage calculation exceeded the approved 70 GB incremental project cap when reserving space for another task image. This guard is separate from NERSC disk capacity and user quota. The calculation is a historical measurement and should be checked again before the next image operation.

| Component | Reported amount |
| --- | --- |
| Project growth | 50.30 GB |
| Container volume growth estimate | 8.04 GB |
| Next image reservation | 15.00 GB |
| Total including reservation | 73.34 GB |
| Approximate space needed to pass | 3.35 GB |

The best identified reclamation candidate is the approximately 7 GB duplicate preservation tar. Upload and verify its durable backup first, then remove only that staging tar. Keep its manifest and checksum, the transfer record, and all original models, adapters, checkpoints, results and ledgers. The uploaded snapshot does not confirm a successful HPSS transfer or deletion.

Copying a model adds another copy. Moving it within the project does not reduce usage. Moving it outside the project would require changing path handling and accounting and should not be used to hide project storage. Keep prepared task images while other model sizes still need them. Do not broadly prune containers or delete unrelated files.

### Next work in order

1. Resolve storage headroom. Verify the archive backup, remove the redundant staging tar, and rerun the storage check. Recovered space can be consumed by later images, so image retention must remain deliberate.

2. Finish the three remaining CPU task environments. SQLFluff 2907, Astroid 1741 and pvlib 1048 each need a usable image, a passing gold reference control and working agent tools. A blank patch check verifies empty prediction handling; it does not execute a negative test control.

3. Finish the eight remaining 1.5B episodes. Reuse the existing study state and token ledgers. If the GPU allocation has expired, start the same paired server on a fresh allocation and reconnect the CPU tunnel. Prepare CPU environments before acquiring GPU time that would otherwise sit idle during builds.

4. Grade the saved predictions and inspect the complete five task summary. Investigate infrastructure errors separately from legitimate unresolved model outcomes. Preserve already completed episodes and their original budgets.

## Remaining model comparisons and final reporting

5. Run the 3B and 7B development comparisons. Reuse validated task environments with separate study states and token ledgers. Each size still requires ten episodes in the uploaded snapshot. Neither model needs additional training before this evaluation.

6. Run the frozen 100 task evaluation after each model passes the documented development acceptance checks. Evaluating all three sizes under both base and LoRA conditions would require 600 final episodes. These final runs have not been established by the uploaded records. Completing development does not mean achieving a particular resolution rate; it means obtaining a complete, valid comparison with explicit outcomes.

7. Complete preservation and reporting. Preserve matching model revisions, adapters, configurations, data identities, generated patches, grader reports and token ledgers. Aggregate earlier attempts and Slurm usage before reporting total training cost.

### Compute accounting requires correction

The final 3B invocation resumed at step 13 and the final 7B invocation resumed at step 147. Their invocation timing and token counters describe those resumed segments, not all earlier work. In particular, the recorded 7B value of 0.145 GPU hours covers only its last three resumed steps. Its reported train loss of approximately 0.00925 is also not a complete training mean. Use validated held out losses for the present quality comparison and aggregate all attempts for cost reporting.

### What can run at the same time

CPU preparation can proceed independently of model serving when storage and resources allow. The CPU agent and GPU server necessarily operate together during prediction. Saved patches can be graded without a model server or GPU.

Concurrent agent controllers sharing one container daemon still require cleanup isolation validation. Use sequential controllers on that shared service for now. Releasing a GPU allocation does not preserve its running server; task state and ledgers must be reused on restart. Node local container images also need to be verified or restored after changing CPU nodes.

### Monitoring and evidence

The progress monitor counts saved artifacts. A recorded running status is not proof that a process is live, and a 30 step bar is an episode budget rather than a percentage of the whole benchmark. Inspect process IDs, child processes and inner build logs when preparation is quiet. Use the project evaluator interpreter rather than an old system Python.

Current study state: results/benchmark_15b_window_v1

Repository evidence and operating instructions:

- README.md - current results and workflow overview.

- manifests/nersc_status.json - structured status snapshot.

- docs/nersc_results_and_challenges.md - detailed record of 33 challenges.

- cloud/EVALUATION_NERSC.md - preparation, serving, tunnels, prediction and grading.

- results/nersc_uploaded/20261124T031613Z - 38 uploaded JSON records.

- results/nersc_results_review/20261124T032614-36127ffd/review.json - 63 passing consistency checks.
