# From Continuation to Consequences

**Learning Action Dynamics in JEPA World Models**

Jin Li<sup>1,\*</sup>, Yijun Shen<sup>4,\*</sup>, Mingxi Huang<sup>1</sup>, Boyao Yang<sup>1</sup>, Jingheng Ma<sup>5</sup>, Zhiwei Yu<sup>4,†</sup>, Sen Cui<sup>1,2,3,†,‡</sup>, Changshui Zhang<sup>1,2,3,†</sup>

<sup>1</sup>Department of Automation, Tsinghua University, <sup>2</sup>Beijing National Research Center for Information Science and Technology, Tsinghua University, <sup>3</sup>Institute for Artificial Intelligence, Tsinghua University, <sup>4</sup>Beijing Academy of Artificial Intelligence, <sup>5</sup>Tensorwell

<sup>\*</sup>Equal contribution. <sup>†</sup>Corresponding authors. <sup>‡</sup>Project leader.

This repository accompanies *From Continuation to Consequences: Learning Action Dynamics in JEPA World Models*. We vary the actions executed during data collection and use inverse dynamics as an auxiliary objective when training LeWM. Closed-loop excitation is the default way to generate this variation. The package includes simulated collection, training, planning, analysis code, and the frozen evaluation pairs. You supply or generate the rollout datasets and model weights.

## Quick start

Use Python 3.11 on Linux with an NVIDIA GPU. Set `CUDA_VISIBLE_DEVICES` and `MUJOCO_EGL_DEVICE_ID` to the physical GPU index. After installation, the small example below collects RGB observations, trains for one batch and prints an evaluation result. Run it from the repository root with a fresh output directory.

```bash
git clone https://github.com/lijin686686/continuation-to-consequences.git
cd continuation-to-consequences
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests
action-dynamics --help

export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
mkdir -p work/smoke
action-dynamics collect push expert work/smoke/expert.h5 --episodes 4
action-dynamics collect push excitation work/smoke/excitation.h5 --episodes 4
action-dynamics scaler work/smoke/expert.h5 work/smoke/expert.json
action-dynamics scaler work/smoke/excitation.h5 work/smoke/excitation.json
action-dynamics train push expert-idm work/smoke/expert.h5 work/smoke/model \
  --workers 0 --epochs 1 --batch-size 2 --limit-batches 1 --init-seed 42
action-dynamics evaluate push work/smoke/model/weights_epoch_1.pt \
  work/smoke/expert.json work/smoke/excitation.json panels/push/object-reverse.npz \
  work/smoke/result.jsonl --first 1 --batch 1
cat work/smoke/result.jsonl
```

The example checks the pipeline. Reference training uses the full configuration. For state-only collection without a display, set `MUJOCO_GL=disable` and add `--states-only`. macOS RGB collection uses `MUJOCO_GL=glfw` with a display.

## Repository structure

| Path | Contents |
| --- | --- |
| `configs/` | Collection, training, planning and summary configurations |
| `panels/` | Frozen start and goal states, target coordinates and row indices by task and split |
| `src/action_dynamics/` | Simulator, LeWM and IDM, CEM and alternative optimizers, statistics and diagnostics |
| `baselines/` | Adapter setup for upstream PLDM, DreamerV3, INTACT, LeWAM, DINO-WM and the simulator-state model |
| `tests/` | CPU tests for the numerical components |
| `NOTICE` | Dependency and baseline credits |

## Training and evaluation

```bash
action-dynamics run push configs/main.json work/main --seed 3072 --panels panels
```

This produces all four arms on one task and seed. Add `--arm expert-idm` to run a single arm. Task names are `push`, `drawer`, `pick-place`, `plate-slide`, `bin-pick`, `window`, and `door-lock`. Use the splits `base`, `effector-only`, and `object-reverse`. Use the same GPU and frozen panel within a comparison.

A training seed sets the data split and order. As in upstream LeWM, model initialization is unseeded by default. Repeat training across seeds to compare distributions. Use `train --init-seed SEED` to control model initialization separately when debugging or testing. The resulting weights also depend on the training runtime and GPU arithmetic.

Evaluation renders goal states from the supplied panels in the simulator. To use goal pixels from a matching dataset, add `--test TEST.h5`. Rendering can shift a pixel channel by one intensity level and can change individual rollout outcomes. To create different panels, collect held-out expert rollouts for each split and run `pairs` on each dataset.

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
| Planner and architecture comparisons and intervals | `optimize TASK OPTIMIZER CHECKPOINT MODEL_SCALER PROPOSAL_SCALER PAIRS OUTPUT`, then `summarize-optimizers RESULTS OUT`. The SMWM objective uses `train --sigreg-weight 0`. The [baseline commands](baselines/README.md) cover the other architectures. |
| PLDM splits | Use `baseline-evaluate` on each split after fitting the two data sources with and without native IDM. Then pass the results to `summarize` with the PLDM arms named like the main arms. |
| DART and expert labels | `compare TASK configs/dart.json DATA WORK`, then `summarize-comparison configs/summary-dart.json RESULTS OUT`. Put the expert results under `RESULTS/reference/`. For the wide-proposal comparison, run with `--proposal excitation` and a separate result directory. |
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
| Conditional action variation | `conditional-variance TASK SOURCE DATASET EXPERT_H5 EXPERT_SCALER OUTPUT`. For the excitation row in the appendix, add `--integrate-noise`. |
| Fixed-update data budgets | `compare` with `budget-750.json` or `budget-1500.json`, then `summarize-comparison configs/summary-budget.json RESULTS OUT`. Supply the full expert and excitation datasets. The loader selects the configured episode prefix and holds the number of optimizer updates fixed. |

For a configured checkpoint reuse experiment, put the source checkpoints under `DATA/checkpoints/TASK/SEED/ARM/`. Use the corresponding model scaler and requested proposal in `DATA`. The paper's diagrams require no simulation code.

## Compute and limitations

Use a single GPU per reference arm. A full Bin-pick training arm took about 7.3 hours on an L40S. The two full Window RGB training sets used about 20 GiB each. Allow space for intermediate shards, the merged dataset and checkpoints. Full comparisons require training all configured seeds and keeping each seed's evaluation outputs for the bootstrap.

NVIDIA EGL is the reference rendering path. Physics and RGB can differ with the platform and simulator runtime. The frozen panels contain simulator states and pair indices. Exact paper cell recovery requires the original weights and their matching evaluation inputs. INTACT uses test action history. The probe and counterfactual commands use held-out observation histories. Small differences in bootstrap endpoints can arise from the order of the paired draws. External baseline dependencies are listed in `NOTICE`.

## Citation

```bibtex
@misc{li2026continuation,
  title  = {From Continuation to Consequences:
            Learning Action Dynamics in JEPA World Models},
  author = {Jin Li and Yijun Shen and Mingxi Huang and Boyao Yang and
            Jingheng Ma and Zhiwei Yu and Sen Cui and Changshui Zhang},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party components.
