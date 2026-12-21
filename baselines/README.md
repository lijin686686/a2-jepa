# External model baselines

The shared data converter and evaluation loop support PLDM and the PyTorch DreamerV3 implementation. Place the separately obtained upstream source on `PYTHONPATH`. The patches apply in the corresponding upstream source directory with `patch -p1`.

| Model | Revision | Patch |
| --- | --- | --- |
| [PLDM](https://github.com/vladisai/PLDM) | `1bd7e564ecd961205bc18b23067b19e9ca24ac90` | `pldm-rgb64.patch` adjusts the encoder's last projection for 64-pixel inputs. |
| [DreamerV3 PyTorch](https://github.com/NM512/dreamerv3-torch) | `6ef8646d807cd10ce0c88e10a7e943211e7fc44c` | `dreamer-model-only.patch` makes TensorBoard optional for model training. |

From the release directory, let `UPSTREAM` name the source directory for the chosen model and `PATCH` its patch from the table.

```bash
patch -p1 -d "$UPSTREAM" < "baselines/$PATCH"
export PYTHONPATH="$UPSTREAM${PYTHONPATH:+:$PYTHONPATH}"
action-dynamics baseline-data DATASET PREPARED
action-dynamics baseline-train push pldm PREPARED SCALER CHECKPOINT_DIR --idm-weight 1.072
action-dynamics baseline-evaluate push CHECKPOINT_DIR/ckpt_final.pt SCALER PAIRS OUT
```

Use `--idm-weight 0` for the PLDM forward-only comparison. For DreamerV3 select `dreamer` and omit the IDM option. Use the scaler for the training dataset when evaluating either baseline. Run the same model on the expert and excitation datasets for each seed.

## INTACT

Add the [INTACT source tree](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9) to `PYTHONPATH`. The adapter imports its intent actor and action block embedder directly. Use a trained LeWM checkpoint for the frozen encoder and predictor.

```bash
export PYTHONPATH="$UPSTREAM${PYTHONPATH:+:$PYTHONPATH}"
action-dynamics intact-encode CHECKPOINT DATASET EMBEDDINGS
action-dynamics intact-train EMBEDDINGS DATASET HEAD_SCALER HEAD_CHECKPOINT --seed SEED
action-dynamics intact-evaluate push CHECKPOINT HEAD_CHECKPOINT HEAD_SCALER MODEL_SCALER PAIRS TEST OUT
```

Fit the head on the expert dataset with the expert model and on the excitation dataset with the excitation model. Store the outcomes by task, seed, arm, and split. Aggregate the paired change with `summarize-comparison configs/summary-baseline.json RESULTS OUT`.

## LeWAM

Use the [LeWAM source tree](https://github.com/MinghaoFu/lewam/tree/ff59c754bd78f108342aad082b9231696abd5eda) with the upstream goal-reaching configuration. The patch prepares the dynamics action blocks separately. For both arms, use the executed-action column for the action head and transition model. The collection HDF5 layout is accepted directly.

```bash
patch -p1 -d "$UPSTREAM" < baselines/lewam-executed-actions.patch
export PYTHONPATH="$UPSTREAM${PYTHONPATH:+:$PYTHONPATH}"
export STABLEWM_HOME="$WORK"
export LEWAM_DYN="$DATASET:action" LEWAM_LABEL="$DATASET:action"
python "$UPSTREAM/scripts/train_lewam.py" --config-name gr dataset_path="$DATASET" \
  run_name="$ARM" run_dir="$OUTPUT" seed="$SEED" train.steps_per_epoch=683 \
  data.source=h5 data.load_in_ram=false data.num_workers=6 data.prefetch_factor=2
action-dynamics lewam-evaluate push "$OUTPUT" PAIRS OUT
```

Set the variables to the upstream source path, a run workspace, the training HDF5, the arm name, the checkpoint directory, and the training seed. Summarize both data sources with `summarize-comparison configs/summary-lewam.json RESULTS OUT`.

## DINO-WM

Use the [AnyGoal source at the pinned revision](https://github.com/galilai-group/AnyGoal/tree/71cf51e9a20684bce1bae2e7c1501b894445bfa8). Supply the [DINOv2-small checkpoint and configurations](https://huggingface.co/facebook/dinov2-small/tree/150c8e7bb7cef2d30ec31b13a517af14840ee3f7). Set `UPSTREAM`, `WORK`, `BACKBONE` and `DATASET` to absolute paths, and set `ARM` and `SEED`. Repeat the commands on both data sources and each seed (3072, 3073 and 3074 in `configs/summary-dino.json`), with a separate `WORK` directory for each seed so checkpoints are not reused. Set `SCALER` to the model's training action scaler and `PROPOSAL` to the shared excitation scaler.

```bash
export PYTHONPATH="$UPSTREAM${PYTHONPATH:+:$PYTHONPATH}"
export STABLEWM_HOME="$WORK" HF_HUB_OFFLINE=1
python -m anygoal.runners.train.train_prejepa dataset_name="$DATASET" \
  '~wm.encoding.proprio' output_model_name="$ARM" subdir="$ARM" seed="$SEED" \
  trainer.devices=1 trainer.strategy=auto num_workers=4 backbone.name="$BACKBONE" \
  wandb.enabled=false
action-dynamics dino-evaluate push "$WORK/checkpoints/$ARM/weights_epoch_10.pt" \
  "$SCALER" "$PROPOSAL" PAIRS OUT --backbone "$BACKBONE"
```

Use the first 100 pairs for each shifted split and add `--first 50` for the base split. Use `summarize-comparison configs/summary-dino.json RESULTS OUT` on outputs stored by task, seed, arm (`expert` or `excitation`) and split.

## Simulator-state world model

Use the same pinned AnyGoal source on `PYTHONPATH` for the predictor. The state normalizer is fit once on the expert features. Use each model's own action scaler and the shared excitation proposal.

```bash
action-dynamics state-data push EXPERT_DATA EXPERT_FEATURES
action-dynamics state-data push EXCITATION_DATA EXCITATION_FEATURES
action-dynamics state-train EXCITATION_FEATURES EXPERT_FEATURES MODEL_SCALER RUN_DIR --seed SEED
action-dynamics state-evaluate push RUN_DIR/weights.pt EXPERT_FEATURES MODEL_SCALER PROPOSAL PAIRS OUT
action-dynamics summarize-comparison configs/summary-state.json RESULTS OUT
```

For the expert arm, train on `EXPERT_FEATURES` using the expert action scaler. Use `--test TEST_FEATURES` with a panel that contains only row indices and goal coordinates.

## Skill-JEPA

We train a post-hoc, state-conditioned action-chunk VAE on each arm's dataset over frozen LeWM embeddings: two-layer MLP encoder and decoder, hidden size 512, LayerNorm and GELU, latent skill dimension 10 on Push and 8 on Drawer, KL weight 0.01, AdamW with learning rate 3e-4, batch size 1024, up to 30 epochs. CEM searches five-skill plans sampled from N(0, I) (300 samples, 30 iterations, top 30), decoded and rolled out through the frozen LeWM predictor. Upstream source information is in `NOTICE`.
