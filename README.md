# A²-JEPA

**From Continuation to Consequences, Learning Action Dynamics in JEPA World Models**

Jin Li<sup>1,\*</sup>, Yijun Shen<sup>4,\*</sup>, Mingxi Huang<sup>1</sup>, Boyao Yang<sup>1</sup>, Jingheng Ma<sup>5</sup>, Zhiwei Yu<sup>4,†</sup>, Sen Cui<sup>1,2,3,5,†,‡</sup>, Changshui Zhang<sup>1,2,3,†</sup>

<sup>1</sup>Department of Automation, Tsinghua University, <sup>2</sup>Beijing National Research Center for Information Science and Technology, Tsinghua University, <sup>3</sup>Institute for Artificial Intelligence, Tsinghua University, <sup>4</sup>Beijing Academy of Artificial Intelligence, <sup>5</sup>Tensorwell

<sup>\*</sup>Equal contribution. <sup>†</sup>Corresponding authors. <sup>‡</sup>Project leader.

<p>
  <a href="https://jinnnn.dev/a2-jepa/">Project page</a> ·
  <a href="https://huggingface.co/lj24/a2-jepa">Model weights</a> ·
  <a href="https://arxiv.org/abs/2612.28528">Paper (arXiv 2612.28528)</a>
</p>

![Action excitation helps world models learn consequences and makes inverse dynamics effective.](assets/teaser.png)

JEPA world models are often trained on expert demonstrations, where the action is almost determined by the state. They learn how a demonstration continues, not what different actions would cause, and often fail when the goal changes. A²-JEPA adds two things to LeWM and leaves its model and planner unchanged at test time:

- **Action excitation** adds noise to the expert's commands during data collection and records the actions that are actually executed.
- **Inverse dynamics (IDM)** predicts the executed action from two consecutive embeddings during training, then is discarded.

## Results

Planning success (%) averaged over seven simulated Meta-World tasks and five training seeds. Base goals lie along expert trajectories. Shifted goals ask for something the expert never demonstrated, such as closing a drawer that it only opens.

| Training | Shifted goals | Base goals |
| --- | ---: | ---: |
| Random actions (no model) | 21.2 | 8.3 |
| Expert demos | 23.9 | 42.4 |
| Expert demos + IDM | 23.6 | 43.5 |
| Action excitation | 45.4 | 60.6 |
| **Action excitation + IDM** | **71.9** | **84.2** |

## Installation

Use Python 3.11 on Linux with an NVIDIA GPU.

```bash
git clone https://github.com/lijin686686/a2-jepa.git
cd a2-jepa
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests
action-dynamics --help
```

## Evaluate the released weights

We release the 140 LeWM models behind the main results table: seven tasks, four training settings and five seeds. This example downloads one model and runs 50 evaluation pairs. It needs no dataset. Set `CUDA_VISIBLE_DEVICES` and `MUJOCO_EGL_DEVICE_ID` to the physical GPU index.

```bash
hf download lj24/a2-jepa \
  --include "drawer/excitation-idm/seed_3072/*" --include "scalers/drawer/*" \
  --local-dir weights

export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
action-dynamics evaluate drawer \
  weights/drawer/excitation-idm/seed_3072/weights.pt \
  weights/scalers/drawer/excitation.json \
  weights/scalers/drawer/excitation.json \
  panels/drawer/object-reverse.npz \
  drawer.jsonl --first 50
```

Each line of `drawer.jsonl` is one rollout with its `success` flag. Remove `--first 50` and use a new output file, such as `drawer_full.jsonl`, to run all 300 pairs. Existing output files are never overwritten. The first scaler belongs to the model: use `expert.json` for `expert` and `expert-idm`. The second sets the planner's action proposal and is `excitation.json` for every model in the main table. Success counts can change slightly between GPUs: planning runs on the GPU, so floating-point differences between GPU models change the search for a few pairs. Re-evaluating the released models on L40S GPUs reproduced over 99.7% of the per-pair outcomes recorded on L40S GPUs. For the one Push seed first evaluated on an A800, about 7% of pairs differed on an L40S; the flips mostly cancelled (net 4 of 3,600 pairs), but one 300-pair result moved by 11 successes.

## Run the full pipeline on a small example

This collects RGB observations, trains for one batch and evaluates the result. It checks the pipeline only. Run it from the repository root with a fresh output directory.

```bash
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

For state-only collection without a display, set `MUJOCO_GL=disable` and add `--states-only`. macOS RGB collection uses `MUJOCO_GL=glfw` with a display.

## Train from scratch

```bash
action-dynamics run push configs/main.json work/main --seed 3072 --panels panels
```

This produces all four arms on one task and seed. Add `--arm expert-idm` to run a single arm. Task names are `push`, `drawer`, `pick-place`, `plate-slide`, `bin-pick`, `window`, and `door-lock`. Use the splits `base`, `effector-only`, and `object-reverse`. Use the same GPU and frozen panel within a comparison.

A training seed sets the data split and order. As in upstream LeWM, model initialization is unseeded by default. Repeat training across seeds to compare distributions. Use `train --init-seed SEED` to control model initialization separately when debugging or testing. The resulting weights also depend on the training runtime and GPU arithmetic.

Evaluation renders goal states from the supplied panels in the simulator. To use goal pixels from a matching dataset, add `--test TEST.h5`. Rendering can shift a pixel channel by one intensity level and can change individual rollout outcomes. To create different panels, collect held-out expert rollouts for each split and run `pairs` on each dataset.

## Repository structure

| Path | Contents |
| --- | --- |
| `configs/` | Collection, training, planning and summary configurations |
| `panels/` | Frozen start and goal states, target coordinates and row indices by task and split |
| `src/action_dynamics/` | Simulator, LeWM and IDM, CEM and alternative optimizers, statistics and diagnostics |
| `baselines/` | Adapter setup for upstream PLDM, DreamerV3, INTACT, LeWAM, DINO-WM and the simulator-state model |
| `docs/` | How to collect the control datasets and reproduce each paper output |
| `tests/` | CPU tests for the numerical components |
| `NOTICE` | Dependency and baseline credits |

## Reproduce the paper

[docs/reproduce.md](docs/reproduce.md) lists the command for each table and figure, and explains how to collect the control datasets (OU-mix, shuffled replay, DART labels and reset-based forking).

## Compute and limitations

All tasks are simulated and short (50 planning steps), and data collection needs an expert that can be queried at every step.

Use a single GPU per reference arm. A full Bin-pick training arm took about 7.3 hours on an L40S. The two full Window RGB training sets used about 20 GiB each. Allow space for intermediate shards, the merged dataset and checkpoints. Full comparisons require training all configured seeds and keeping each seed's evaluation outputs for the bootstrap.

NVIDIA EGL is the reference rendering path. Physics and RGB can differ with the platform and simulator runtime. The frozen panels contain simulator states and pair indices. Exact paper cell recovery requires the original weights and their matching evaluation inputs. INTACT uses test action history. The probe and counterfactual commands use held-out observation histories. Small differences in bootstrap endpoints can arise from the order of the paired draws. External baseline dependencies are listed in `NOTICE`.

## Citation

```bibtex
@misc{li2026a2jepa,
  title  = {{A$^2$-JEPA}: From Continuation to Consequences,
            Learning Action Dynamics in JEPA World Models},
  author = {Jin Li and Yijun Shen and Mingxi Huang and Boyao Yang and
            Jingheng Ma and Zhiwei Yu and Sen Cui and Changshui Zhang},
  year   = {2026},
  eprint = {2612.28528},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url    = {https://arxiv.org/abs/2612.28528}
}
```

## License

The code is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party components.
