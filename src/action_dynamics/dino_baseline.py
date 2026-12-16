"""Evaluate the AnyGoal patch predictor with the shared physical CEM proposal."""

from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate import BUDGET, image_transform
from .pairs import goal_images
from .protocol import ACTION_DIMS, HAND_TOLERANCE, OBJECT_TOLERANCE, make_environment
from .state_baseline import action_scaler

BLOCK, HORIZON = 5, 5


def dino_cem(model, frames, goals, pair_ids, step, generator, proposal, samples, iterations):
    mean, width, low, high = proposal
    count, device = len(frames), mean.device
    for field in ("_goal_cached_info", "_init_cached_info"):
        if hasattr(model, field):
            delattr(model, field)
    ids = torch.as_tensor(pair_ids, dtype=torch.float32, device=device)
    info = {
        "pixels": frames[:, None, None].expand(count, samples, 1, *frames.shape[1:]).to(device),
        "goal": goals[:, None, None].expand(count, samples, 1, *goals.shape[1:]).to(device),
        "action": torch.zeros(count, samples, 1, mean.numel(), device=device),
        "id": ids[:, None].expand(count, samples).contiguous(),
        "step_idx": torch.full((count, samples), float(step), device=device),
    }
    mean = mean.expand(count, HORIZON, -1).clone()
    width = width.expand(count, HORIZON, -1).clone()
    mixed_precision = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    for _ in range(iterations):
        candidates = torch.randn(count, samples, HORIZON, mean.shape[-1], generator=generator, device=device)
        candidates = candidates * width.unsqueeze(1) + mean.unsqueeze(1)
        candidates[:, 0] = mean
        candidates = torch.maximum(torch.minimum(candidates, high), low)
        with torch.inference_mode(), mixed_precision:
            costs = model.get_cost(dict(info), candidates).float()
        indices = torch.topk(costs, k=min(30, samples), dim=1, largest=False).indices
        elite = candidates[torch.arange(count, device=device)[:, None], indices]
        mean, width = elite.mean(1), elite.std(1)
    return mean


def dino_evaluate(task, checkpoint, scaler, proposal_scaler, pairs, test, output, batch=1,
                  first=100, seed=42, device="cuda", samples=300, iterations=30, backbone=None):
    import h5py
    import hdf5plugin  # noqa: F401
    import stable_worldmodel as swm

    overrides = {"encoder.name": str(Path(backbone).resolve(strict=True))} if backbone else None
    model = swm.wm.utils.load_pretrained(
        str(checkpoint.resolve(strict=True)), extra_args=overrides
    ).to(device).eval().requires_grad_(False)
    transform = image_transform()
    model_mean, model_std = action_scaler(scaler)
    proposal_mean, proposal_std = action_scaler(proposal_scaler)

    def tile(value):
        return torch.as_tensor(np.tile(np.asarray(value, np.float64), BLOCK), dtype=torch.float32, device=device)

    mean, scale = tile(model_mean), tile(model_std)
    proposal = ((tile(proposal_mean) - mean) / scale, tile(proposal_std) / scale,
                (-1 - mean) / scale, (1 - mean) / scale)
    action_dim = ACTION_DIMS[task]
    renderer = make_environment(task)
    envs = [make_environment(task,renderer=False) for _ in range(batch)]
    with np.load(pairs, allow_pickle=False) as source:
        panel = dict(source)

    def image(pixel):
        return transform(torch.from_numpy(np.ascontiguousarray(pixel)).permute(2, 0, 1))

    archive = h5py.File(test, "r") if test is not None else nullcontext()
    with archive as source:
        requested = {key: values[:first] for key, values in panel.items()}
        targets = torch.stack([image(pixel) for pixel in goal_images(requested, source, renderer)])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        for start in range(0, len(targets), batch):
            stop = min(start + batch, len(targets))
            selected = envs[:stop - start]
            ids = list(range(start, stop))
            goals = targets[start:stop]
            cut = slice(start, stop)
            generator = torch.Generator(device=device).manual_seed(seed + start)
            hand_goal, object_goal = panel["goal_hand"][cut], panel["goal_obj"][cut]
            for env, state in zip(selected, panel["start_state"][cut], strict=True):
                env.set_state(state)

            def errors():
                hand = np.stack([env.hand() for env in selected])
                obj = np.stack([env.obj() for env in selected])
                return np.linalg.norm(hand - hand_goal, axis=-1), np.linalg.norm(obj - object_goal, axis=-1)

            start_hand, start_obj = errors()
            min_hand, min_obj = start_hand.copy(), start_obj.copy()
            success, first_hit = np.zeros(len(selected), bool), np.full(len(selected), -1)
            for step in range(BUDGET):
                block_index = step % (HORIZON * BLOCK)
                if block_index == 0:
                    frames = torch.stack([image(env.render(via=renderer)) for env in selected])
                    normalized = dino_cem(model, frames, goals, ids, step, generator, proposal, samples, iterations)
                    physical = (normalized * scale + mean).reshape(len(selected), HORIZON * BLOCK, action_dim)
                    plan = np.clip(physical.cpu().numpy().astype(np.float64), -1, 1)
                for env, action in zip(selected, plan[:, block_index], strict=True):
                    env.step(action)
                hand, obj = errors()
                reached = (hand <= HAND_TOLERANCE) & (obj <= OBJECT_TOLERANCE[task])
                first_hit[reached & ~success] = step + 1
                success |= reached
                min_hand, min_obj = np.minimum(min_hand, hand), np.minimum(min_obj, obj)
            for j, k in enumerate(ids):
                row = dict(
                    k=k, ep=int(panel["ep"][k]), t=int(panel["t"][k]), success=bool(success[j]),
                    first=int(first_hit[j]), err_hand0=float(start_hand[j]), err_obj0=float(start_obj[j]),
                    err_hand=float(hand[j]), err_obj=float(obj[j]), min_hand=float(min_hand[j]),
                    min_obj=float(min_obj[j]), runaway=bool(hand[j] > max(0.1, 2 * start_hand[j])),
                )
                stream.write(json.dumps(row) + "\n")
            stream.flush()
