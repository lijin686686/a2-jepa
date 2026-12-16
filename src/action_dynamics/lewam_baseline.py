"""Meta-World evaluation with the upstream LeWAM gradient planner."""

from contextlib import nullcontext
import json

import numpy as np
import torch

from .evaluate import BUDGET, PlanningEnvironment, image_transform
from .pairs import goal_images
from .protocol import ACTION_DIMS, HAND_TOLERANCE, OBJECT_TOLERANCE, make_environment

FRAMESKIP = 5


def make_policy(model, config, action_dim, transform, seed):
    from lewam.eval.planners import LeWAMPlanner

    return LeWAMPlanner(
        model=model, cfg=config, frameskip=FRAMESKIP, action_dim=action_dim, h0=25 / FRAMESKIP,
        transform={"pixels": transform, "goal": transform}, flow_seed=seed,
        plan_mode="grad", num_proposals=32, rollout_steps=1, exec_actions_per_plan=FRAMESKIP,
        plan_random_candidates=False, plan_goal_time=True, grad_steps=5, grad_lr=0.05,
        grad_clip=10.0, grad_tr=0.01, grad_action_clip=3.0, grad_all_k=True,
    )


def rollout(task, model, config, transform, panel, goals, envs, renderer, start, seed, budget):
    count, action_dim = len(envs), ACTION_DIMS[task]
    policy = make_policy(model, config, action_dim, transform, seed + start)
    policy.set_env(PlanningEnvironment(count, action_dim))
    goal = goals[:, None]
    hand_goal, object_goal = panel["goal_hand"], panel["goal_obj"]
    for env, state in zip(envs, panel["start_state"], strict=True):
        env.set_state(state)

    def errors():
        hand = np.stack([env.hand() for env in envs])
        obj = np.stack([env.obj() for env in envs])
        return np.linalg.norm(hand - hand_goal, axis=-1), np.linalg.norm(obj - object_goal, axis=-1)

    hand_start, obj_start = errors()
    hand_min, obj_min = hand_start.copy(), obj_start.copy()
    success, first = np.zeros(count, bool), np.full(count, -1)
    action_magnitude = np.zeros(count)
    for step in range(budget):
        rgb = np.stack([env.render(via=renderer) for env in envs])[:, None]
        action = np.asarray(policy.get_action({"pixels": rgb, "goal": goal}), np.float64).reshape(count, action_dim)
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite action from the LeWAM planner.")
        action = np.clip(action, -1, 1)
        for env, action_row in zip(envs, action, strict=True):
            env.step(action_row)
        action_magnitude += np.abs(action).mean(1)
        hand, obj = errors()
        hit = (hand <= HAND_TOLERANCE) & (obj <= OBJECT_TOLERANCE[task])
        first[hit & ~success] = step + 1
        success |= hit
        hand_min, obj_min = np.minimum(hand_min, hand), np.minimum(obj_min, obj)
    return [dict(k=start + j, ep=int(panel["ep"][j]), t=int(panel["t"][j]),
                 success=bool(success[j]), first=int(first[j]), err_hand0=float(hand_start[j]),
                 err_obj0=float(obj_start[j]), err_hand=float(hand[j]), err_obj=float(obj[j]),
                 min_hand=float(hand_min[j]), min_obj=float(obj_min[j]),
                 mean_abs_a=float(action_magnitude[j] / budget),
                 runaway=bool(hand[j] > max(0.10, 2 * hand_start[j]))) for j in range(count)]


def evaluate(task, run, pairs, test, output, batch=50, first=None, seed=42, budget=BUDGET, device="cuda"):
    import h5py
    import hdf5plugin  # noqa: F401
    from lewam.eval.loaders import get_checkpoint_path
    from lewam.models.lewam import build_model

    config = json.loads((run / "lewam_config.json").read_text())
    if int(config["action_raw_dim"]) != ACTION_DIMS[task] or int(config["fs"]) != FRAMESKIP:
        raise ValueError("The checkpoint action dimensions or frameskip differ from the task.")
    config.setdefault("action_dim", int(config["fs"]) * int(config["action_raw_dim"]))
    model = build_model(config)
    model.load_state_dict(torch.load(get_checkpoint_path(run, "lewam", "best"), map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    transform = image_transform()
    with np.load(pairs, allow_pickle=False) as pair_file:
        panel = dict(pair_file)
    count = len(panel["ep"]) if first is None else min(first, len(panel["ep"]))
    envs = [make_environment(task, renderer=False) for _ in range(batch)]
    renderer = make_environment(task)
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = h5py.File(test, "r") if test is not None else nullcontext()
    with archive as source, output.open("x") as stream:
        if source is not None and not np.allclose(source["state"][int(panel["row"][0])], panel["start_state"][0]):
            raise ValueError("The panel does not index the supplied test dataset.")
        for start in range(0, count, batch):
            stop = min(start + batch, count)
            block = {key: value[start:stop] for key, value in panel.items()}
            rows = rollout(task, model, config, transform, block, goal_images(block, source, renderer),
                           envs[:stop - start], renderer, start, seed, budget)
            stream.writelines(json.dumps(row) + "\n" for row in rows)
            stream.flush()
