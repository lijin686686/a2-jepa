"""Closed-loop evaluation with a shared physical action proposal."""

from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np
import torch

from .cem import PhysCEM, batch_safe_criterion
from .optimizers import Planner
from .pairs import goal_images, success
from .protocol import (
    ACTION_DIMS, HAND_TOLERANCE, OBJECT_TOLERANCE, SPLITS, TASKS, make_environment,
)
from .scaler import load_scaler

BUDGET = 50
OPTIMIZER_SETTINGS = {
    "cem": (3000, 1, 5),
    "icem": (3000, 1, 5),
    "mppi": (3000, 1, 5),
    "gbp": (300, 300, 16),
    "hybrid": (4250, 1, 3),
}


class PlanningEnvironment:
    def __init__(self, count, action_dim):
        from gymnasium.spaces import Box

        self.num_envs = count
        self.action_space = Box(-1, 1, (count, action_dim), np.float32)
        self.single_action_space = Box(-1, 1, (action_dim,), np.float32)


def normalize_targets(node):
    if isinstance(node, dict):
        target = node.get("_target_", "")
        if target.startswith(("jepa.", "module.")):
            node["_target_"] = f"action_dynamics.lewm.{target}"
        elif target == "film.FiLMPredictor":
            node["_target_"] = "action_dynamics.auxiliary.FiLMPredictor"
        for value in node.values():
            normalize_targets(value)
    elif isinstance(node, list):
        for value in node:
            normalize_targets(value)
    return node


def load_checkpoint(checkpoint):
    from hydra.utils import instantiate

    path = Path(checkpoint).resolve(strict=True)
    config = json.loads(path.with_name("config.json").read_text())
    model = instantiate(normalize_targets(config))
    weights = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    for name in sorted(weights.keys() - expected.keys()):
        if name.startswith("aux_"):
            del weights[name]
    model.load_state_dict(weights, strict=True)
    for name, tensor in model.state_dict().items():
        if tensor.dtype != weights[name].dtype or tensor.layout != weights[name].layout or not torch.equal(tensor, weights[name]):
            raise ValueError(f"Inference tensor differs from checkpoint: {name}")
    return model


def image_transform():
    import stable_pretraining as spt
    from torchvision.transforms import v2 as T

    return T.Compose([
        T.ToImage(), T.ToDtype(torch.float32, scale=True),
        T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(size=224),
    ])


def batch_rollout(task, model, scaler, proposal, panel, goals, envs, shared, transform,
                  batch_start, seed, device, optimizer, samples, restarts, replan=None,
                  trace=None, baseline=False):
    import stable_worldmodel as swm
    from stable_worldmodel.solver import CEMSolver

    count = len(panel["ep"])
    action_dim = ACTION_DIMS[task]
    base = CEMSolver(
        model, batch_size=count, num_samples=samples, var_scale=1.0, n_steps=30,
        topk=30, device=device, seed=seed + batch_start,
    )
    args = (base, scaler.mean_, scaler.scale_, proposal["mean"], proposal["scale"])
    timing = []
    if baseline:
        solver = base
    elif optimizer is None:
        solver = PhysCEM(*args, clip=True)
    else:
        solver = Planner(*args, optimizer, samples, action_dim, timing, restarts)
    if replan is None:
        plan = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5)
    else:
        horizon, interval = replan
        if (horizon, interval) not in ((5, 1), (10, 5)):
            raise ValueError("Replanning schedules are (5, 1) or (10, 5) action blocks.")
        plan = swm.PlanConfig(horizon=horizon, receding_horizon=interval,
                              action_block=5, warm_start=False)
    policy = swm.policy.WorldModelPolicy(
        solver=solver, config=plan, process={"action": scaler},
        transform={"pixels": transform, "goal": transform},
    )
    policy.set_env(PlanningEnvironment(count, action_dim))
    goals = goals[:, None]
    for env, state in zip(envs, panel["start_state"], strict=True):
        env.set_state(state)

    def errors():
        hand = np.stack([env.hand() for env in envs])
        obj = np.stack([env.obj() for env in envs])
        return np.linalg.norm(hand - panel["goal_hand"], axis=-1), np.linalg.norm(obj - panel["goal_obj"], axis=-1)

    hand_start, object_start = errors()
    hand, obj = hand_start, object_start
    if trace is not None:
        trace("goals", goals[:, 0], hand_start, object_start, envs)
    succeeded = np.zeros(count, bool)
    first = np.full(count, -1)
    min_hand, min_object = hand_start.copy(), object_start.copy()
    for step in range(BUDGET):
        image = np.stack([env.render(via=shared) for env in envs])[:, None]
        if trace is not None:
            trace(step, image[:, 0], hand, obj, envs)
        info = {"pixels": image, "goal": goals, "action": np.zeros((count, 1, action_dim), np.float32)}
        action = np.clip(np.asarray(policy.get_action(info), np.float64).reshape(count, action_dim), -1, 1)
        for env, action_row in zip(envs, action, strict=True):
            env.step(action_row)
        hand, obj = errors()
        hit = (hand <= HAND_TOLERANCE) & (obj <= OBJECT_TOLERANCE[task])
        first[hit & ~succeeded] = step + 1
        succeeded |= hit
        min_hand = np.minimum(min_hand, hand)
        min_object = np.minimum(min_object, obj)
    if trace is not None:
        trace(BUDGET, np.stack([env.render(via=shared) for env in envs]), hand, obj, envs)
    rows = []
    for j in range(count):
        rows.append(dict(k=batch_start+j, ep=int(panel["ep"][j]), t=int(panel["t"][j]),
                         success=bool(succeeded[j]), first=int(first[j]),
                         err_hand0=float(hand_start[j]), err_obj0=float(object_start[j]),
                         err_hand=float(hand[j]), err_obj=float(obj[j]),
                         min_hand=float(min_hand[j]), min_obj=float(min_object[j]),
                         runaway=bool(hand[j] > max(0.10, 2 * hand_start[j]))))
    return rows


def evaluate(task, checkpoint, model_scaler, proposal_scaler, pairs, test, output, *,
             batch=None, seed=42, device="cuda", optimizer=None, first=None, replan=None,
             case=None, trace=None):
    model = load_checkpoint(checkpoint).to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    batch_safe_criterion(model)
    evaluate_model(task, model, image_transform(), model_scaler, proposal_scaler, pairs, test, output,
                   batch=batch, seed=seed, device=device, optimizer=optimizer, first=first,
                   replan=replan, case=case, trace=trace)


def evaluate_model(task, model, transform, model_scaler, proposal_scaler, pairs, test, output, *,
                   batch=None, seed=42, device="cuda", optimizer=None, first=None, replan=None,
                   case=None, trace=None, baseline=False):
    import h5py
    import hdf5plugin  # noqa: F401

    samples, restarts, standard_batch = (300, 1, 50) if optimizer is None else OPTIMIZER_SETTINGS[optimizer]
    batch = standard_batch if batch is None else batch
    with np.load(pairs, allow_pickle=False) as frozen:
        panel = dict(frozen)
    count = len(panel["ep"]) if first is None else min(first, len(panel["ep"]))
    if case is not None and not 0 <= case < count:
        raise ValueError("The requested pair is outside the evaluation panel.")
    scaler = load_scaler(model_scaler)
    proposal = json.loads(Path(proposal_scaler).read_text())
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    envs = [make_environment(task, renderer=False) for _ in range(batch)]
    shared = make_environment(task)
    archive = h5py.File(test, "r") if test is not None else nullcontext()
    if test is None and "goal_state" not in panel:
        raise ValueError("Supply a test HDF5 for panels recorded without goal states.")
    with archive as data, output.open("x") as stream:
        starts = range(0, count, batch) if case is None else (case // batch * batch,)
        for start in starts:
            began = time.monotonic()
            stop = min(start + batch, count)
            block = {key: value[start:stop] for key, value in panel.items()}
            goals = goal_images(block, data, shared)
            rows = batch_rollout(
                task, model, scaler, proposal, block, goals, envs[:stop-start], shared, transform,
                start, seed, device, optimizer, samples, restarts, replan=replan, trace=trace,
                baseline=baseline,
            )
            stream.writelines(json.dumps(row) + "\n" for row in rows)
            stream.flush()
            print(f"Pairs {start}-{stop}: {time.monotonic() - began:.0f}s", flush=True)


def random_actions(task, split, pairs, output, seed):
    env = make_environment(task, renderer=False)
    task_index, split_index = TASKS.index(task), SPLITS.index(split)
    action_dim = ACTION_DIMS[task]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(pairs, allow_pickle=False) as panel, output.open("x") as stream:
        for k, start in enumerate(panel["start_state"]):
            rng = np.random.default_rng([seed, task_index, split_index, k])
            env.set_state(start)
            first = -1
            for step, action in enumerate(rng.uniform(-1, 1, (BUDGET, action_dim)), 1):
                env.step(action)
                if first < 0 and success(task, env.hand(), env.obj(), panel["goal_hand"][k], panel["goal_obj"][k]):
                    first = step
            stream.write(json.dumps(dict(k=k, ep=int(panel["ep"][k]), t=int(panel["t"][k]),
                                         success=first >= 0, first=first)) + "\n")
