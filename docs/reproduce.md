# Reproducing the paper

Run all commands from the repository root after installing the package. See the [README](../README.md) for installation and the main experiment.

## Collection controls

```bash
action-dynamics collect push ou work/push/ou.h5
action-dynamics mix work/push/ou-mix.h5 work/push/expert.h5:0:1500 work/push/ou.h5:0:1500
action-dynamics collect push shuffled work/push/shuffled.h5 --replay work/push/excitation.h5
action-dynamics mix work/push/dart.h5 work/push/excitation.h5:0:3000 --dart
action-dynamics collect push excitation work/push/excitation-low.h5 --dose low
action-dynamics dose work/push/excitation-low.h5
action-dynamics collect-forks push work/push/expert.h5 work/push/expert.json work/push/forks
```

OU-mix joins expert and open-loop Ornstein-Uhlenbeck episodes. Shuffled replay permutes the executed action blocks and replays them open loop. DART keeps the excited rollout states and relabels the actions with the expert commands evaluated at those states. The mixed and relabeled HDF5 files reference the source pixels. Keep the source files available. Use `scaler DATASET OUTPUT` for every prepared dataset. The model scaler and the physical proposal scaler can be different.

Reset-based forking restores individual expert states and executes the nominal and perturbed action blocks from each state. Prepare both training datasets and their scalers, and put the branch outputs in the `forks` subdirectory of the data directory for `configs/forking.json`.

Use `compare TASK CONFIG DATA OUTPUT --seed SEED` after preparing the datasets. The config names the HDF5 datasets, scalers and arm settings. Put those files and the split-named pair files in `DATA`. If split-named test HDF5 files are present, `compare` uses their goal pixels. Results use `TASK/SEED/ARM/SPLIT.jsonl` within the run's `results/` directory. Summary configs specify this layout and label each contrast. Inspect a config's `inputs` when combining results from different runs.

## Paper outputs

Use `action-dynamics` before each command. `RESULTS` is the root of the evaluation outputs, and `OUT` is the summary file. Tables use paired two-level bootstrap intervals unless specified otherwise.

| Paper output | Command or workflow |
| --- | --- |
| Main planning results, intervals and split breakdown | `run`, then `summarize RESULTS OUT`. To include random actions, use `random TASK SPLIT PAIRS OUTPUT --seed SEED` and save as the `random` arm. Select each Bin-pick cohort with `summarize --tasks bin-pick --seeds ...`. |
| Planner and architecture comparisons and intervals | `optimize TASK OPTIMIZER CHECKPOINT MODEL_SCALER PROPOSAL_SCALER PAIRS OUTPUT`, then `summarize-optimizers RESULTS OUT`. The SMWM objective uses `train --sigreg-weight 0`. The [baseline commands](../baselines/README.md) cover the other architectures. |
| PLDM splits | Use `baseline-evaluate` on each split after fitting the two data sources with and without native IDM. Then pass the results to `summarize` with the PLDM arms named like the main arms. |
| DART and expert labels | `compare TASK configs/dart.json DATA WORK --seed SEED` for each seed listed under `task_seeds` in `configs/summary-dart.json`, then `summarize-comparison configs/summary-dart.json RESULTS OUT`. Put the expert results under `RESULTS/reference/`. For the wide-proposal comparison, run with `--proposal excitation` and a separate result directory. |
| Collection controls and trade-off plot | `compare` with `ou-mix.json` or `shuffled.json`, followed by `summarize-comparison` with the corresponding `summary-collection-*.json` config. Use `plot-collection FIGURE LABEL=CSV ...` for the trade-off. Use `summary-ou-mix.json` for Pick-place and Bin-pick. For reset-based forking, use `collect-forks`, `compare` with `forking.json`, and `summarize-comparison` with `summary-forking.json`. |
| Noise and realized excitation | `dose DATASET`. Per-task collection scales are packaged with the code. |
| Success versus dose | `compare` with each `dose-*.json` config, then `summarize-comparison configs/summary-dose.json RESULTS OUT`. Generate the zero-dose series with `summary-zero-dose.json` on the main experiment results. Use `dose` to obtain the horizontal values, then `plot-comparison FIGURE TASK@DOSE=CSV ... --metric excitation --metric joint --xlabel 'Realized dose' --shade-idm`. |
| Fixed starts | `fixed-start TASK EXPERT_H5 EXCITATION_H5 OUTPUT_DIR`, then `compare` with `fixed-start.json` and `summarize-comparison` with `summary-fixed-start.json`. |
| Frozen encoders | `freeze-encoder CHECKPOINT EXCITATION_H5 OUTPUT`, then `evaluate` and `summarize-comparison` with `summary-frozen-encoder.json`. |
| SIGReg crossed with IDM | `compare` with `sigreg-idm.json`, then `summarize-comparison` with `summary-sigreg-idm.json`. |
| SIGReg weight | `compare` with `sigreg-weight.json`, then `summarize-comparison` with `summary-sigreg-weight.json`. |
| Three-step IDM | `compare` with `three-step-idm.json`, then `summarize-comparison` with `summary-three-step-idm.json`. |
| Replanning schedules | `compare` with `replan-every-block.json` and `replan-long-horizon.json`, then `summarize-comparison` with `summary-replan.json` with both schedules under the configured result subdirectories. |
| Expert-scaled proposal | `compare` with `expert-proposal.json`, then `summarize-comparison` with `summary-expert-proposal.json`. |
| Doubled expert data | Collect the second expert tranche with `--seed 1003000`, combine the episodes with `mix`, and run `compare` and `summarize-comparison` with the doubled-expert configs. |
| Alternative auxiliary objectives | `compare` with `auxiliary-objectives.json`, then `summarize-comparison` with `summary-auxiliary-objectives.json` and `plot-auxiliary SUMMARY FIGURE`. |
| Frozen representation probes | `probe TASK CHECKPOINT TEST_DIR OUT` for each checkpoint, then `summarize-probes RESULTS OUT`. Name probe outputs `SEED/ARM.json`. |
| Action response and candidate ranking | `counterfactual-pool TASK PAIR_DIR TEST_DIR EXPERT_SCALER EXCITATION_SCALER OUT`, then `counterfactual-score CHECKPOINT SCALER POOL OUT`. Put scores in `TASK/SEED/ARM.npz` for `summarize-responses RESULTS OUT` and `plot-responses SUMMARY FIGURE`. |
| Case trajectories | `case-rollout TASK CHECKPOINT SCALER PROPOSAL PAIRS DIRECTORY --pair INDEX`, then `plot-case FIGURE ARM=TRAJECTORY ...`. |
| Conditional action variation | `conditional-variance TASK SOURCE DATASET EXPERT_H5 EXPERT_SCALER OUTPUT`. For the excitation values in Section 3 (0.923 to 2.061), add `--integrate-noise`. |
| Fixed-update data budgets | `compare` with `budget-750.json` or `budget-1500.json`, then `summarize-comparison configs/summary-budget.json RESULTS OUT`. Supply the full expert and excitation datasets. The loader selects the configured episode prefix and holds the number of optimizer updates fixed. |

For a configured checkpoint reuse experiment, put the source checkpoints under `DATA/checkpoints/TASK/SEED/ARM/`. Use the corresponding model scaler and requested proposal in `DATA`. The paper's diagrams require no simulation code.
