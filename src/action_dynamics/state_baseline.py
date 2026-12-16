"""Full simulator-state baseline on Push and Drawer."""
import json
import math

import numpy as np
import torch

from .evaluate import BUDGET
from .pairs import set_goal_state
from .protocol import ACTION_DIMS, HAND_TOLERANCE, OBJECT_TOLERANCE, make_environment

FRAMESKIP, HISTORY, CLIP_FRAMES, GOAL_DIM = 5, 3, 4, 7


def state_feature(task, env, state):
    relevant = env.obs()[:GOAL_DIM]
    dynamic = state[:env.m.nq + env.m.nv + 3]
    extra = [state[-3:]] if task == "drawer" else []
    return np.concatenate([relevant, dynamic, *extra]).astype(np.float32)


def state_features(task, dataset, output):
    import h5py
    import hdf5plugin  # noqa: F401

    env = make_environment(task, renderer=False)
    with h5py.File(dataset, "r") as source:
        states = source["state"]
        env.set_state(states[0])
        features = np.empty((len(states), len(state_feature(task, env, states[0]))), np.float32)
        for first in range(0, len(states), 5000):
            for row, state in enumerate(states[first:first + 5000], first):
                env.set_state(state)
                features[row] = state_feature(task, env, state)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            np.savez(stream, state=features, action=source["action"][:], lengths=source["ep_len"][:])


def state_scaler(expert):
    with np.load(expert, allow_pickle=False) as source:
        features = source["state"].astype(np.float64)
    mean, scale = features.mean(0), features.std(0)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def action_scaler(path):
    data = json.loads(path.read_text())
    return np.asarray(data["mean"]), np.asarray(data["scale"])


def predictor(state_dim, action_dim):
    from anygoal.wm.toy_predictors import AdaLNActionPredictor

    return AdaLNActionPredictor(state_dim=state_dim, action_dim=action_dim, action_frameskip=FRAMESKIP,
                                action_embed_dim=10, history_size=HISTORY, hidden_dim=192, depth=6,
                                heads=16, dim_head=64, mlp_dim=2048, dropout=0.1, emb_dropout=0.0)


def state_train(dataset, expert, scaler, output, seed, epochs=100, batch=256, device="cuda", max_updates=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean, scale = state_scaler(expert)
    action_mean, action_scale = action_scaler(scaler)
    with np.load(dataset, allow_pickle=False) as source:
        states = torch.as_tensor(((source["state"] - mean) / scale).astype(np.float32), device=device)
        actions = torch.as_tensor(((source["action"] - action_mean) / action_scale).astype(np.float32), device=device)
        lengths = source["lengths"]
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    starts = np.concatenate([o + np.arange(0, n - CLIP_FRAMES * FRAMESKIP + 1)
                             for o, n in zip(offsets, lengths, strict=True)])
    indices = torch.randperm(len(starts), generator=torch.Generator().manual_seed(seed)).numpy()
    cutoff = int(round(0.9 * len(starts)))
    train, validation = starts[indices[:cutoff]], starts[indices[cutoff:]]
    frame_offsets = torch.arange(CLIP_FRAMES, device=device) * FRAMESKIP
    action_offsets = frame_offsets[:, None] + torch.arange(FRAMESKIP, device=device)[None]

    def samples(rows):
        rows = torch.as_tensor(rows, device=device)
        return (states[rows[:, None] + frame_offsets[None]],
                actions[rows[:, None, None] + action_offsets[None]].reshape(len(rows), CLIP_FRAMES, -1))

    model = predictor(states.shape[-1], actions.shape[-1]).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    steps = math.ceil(cutoff / batch)
    if max_updates is not None:
        steps = min(steps, max_updates)
    total = epochs * steps

    def multiplier(step):
        if step < steps:
            return (step + 1) / steps
        return 0.5 * (1 + math.cos(math.pi * (step - steps) / max(1, total - steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "loss.jsonl").open("x") as log:
        for epoch in range(epochs):
            order = train[rng.permutation(cutoff)]
            training_loss = 0.0
            for step in range(steps):
                state, action = samples(order[step * batch:(step + 1) * batch])
                with torch.autocast(device.split(":")[0], dtype=torch.bfloat16):
                    loss = model.loss(state, action)["loss"]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                training_loss += loss.item()
            model.eval()
            val_loss, val_future, rows = 0.0, 0.0, 0
            with torch.no_grad(), torch.autocast(device.split(":")[0], dtype=torch.bfloat16):
                for step in range(0, len(validation), 4096):
                    state, action = samples(validation[step:step + 4096])
                    losses = model.loss(state, action)
                    val_loss += losses["loss"].item() * len(state)
                    val_future += losses["future_loss"].item() * len(state)
                    rows += len(state)
            model.train()
            log.write(json.dumps(dict(epoch=epoch + 1, train=training_loss / steps,
                                      validation=val_loss / rows, future=val_future / rows)) + "\n")
            log.flush()
    torch.save(model.state_dict(), output / "weights.pt")


def terminal(model, initial, candidates):
    from anygoal.wm.toy_predictors.common import append_rollout_step, prepare_planning_inputs

    count, samples = candidates.shape[:2]
    dim = initial.shape[-1]
    repeated = initial[:, None, None].expand(count, samples, 1, dim).float()
    states, history, planned, _, _, _ = prepare_planning_inputs(
        model, {"state": repeated, "goal_state": repeated}, candidates)
    prediction = states[:, -1]
    for action in planned.unbind(dim=1):
        window = torch.cat((history[:, -(model.history_size - 1):], action[:, None]), dim=1)
        prediction = model(states[:, -model.history_size:], window)
        states, history = append_rollout_step(states, history, action, prediction)
    return prediction.float().view(count, samples, dim)


def state_cem(model, start, goal, proposal, seed, samples=300, iterations=30):
    mean, width, low, high = proposal
    count = len(start)
    device = start.device
    generator = torch.Generator(device=device).manual_seed(seed)
    mean = mean.expand(count, 5, -1).clone()
    width = width.expand(count, 5, -1).clone()
    for _ in range(iterations):
        candidates = torch.randn(count, samples, 5, mean.shape[-1], generator=generator, device=device)
        candidates = candidates * width.unsqueeze(1) + mean.unsqueeze(1)
        candidates[:, 0] = mean
        candidates = torch.maximum(torch.minimum(candidates, high), low)
        with torch.inference_mode():
            predicted = terminal(model, start, candidates)
        costs = ((predicted[..., :GOAL_DIM] - goal[:, None]) ** 2).sum(-1)
        choices = torch.topk(costs, k=min(30, samples), dim=1, largest=False).indices
        elite = candidates[torch.arange(count, device=device)[:, None], choices]
        mean, width = elite.mean(1), elite.std(1)
    return mean


def state_evaluate(task, checkpoint, expert, scaler, proposal_scaler, pairs, test, output,
                   batch=50, first=None, device="cuda", samples=300, iterations=30):
    mean, scale = state_scaler(expert)
    am, ast = action_scaler(scaler)
    pm, pst = action_scaler(proposal_scaler)

    def tile(value):
        return torch.as_tensor(np.tile(np.asarray(value, np.float64), FRAMESKIP), dtype=torch.float32, device=device)

    proposal = ((tile(pm) - tile(am)) / tile(ast), tile(pst) / tile(ast),
                (-1 - tile(am)) / tile(ast), (1 - tile(am)) / tile(ast))
    action_dim = ACTION_DIMS[task]
    model = predictor(len(mean), action_dim)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device).eval().requires_grad_(False)
    envs = [make_environment(task, renderer=False) for _ in range(batch)]
    with np.load(pairs, allow_pickle=False) as source:
        panel = dict(source)
    if test is None:
        restored = []
        env = envs[0]
        if "goal_state" not in panel:
            raise ValueError("Supply a test feature file for panels recorded without goal states.")
        for state, hand, obj in zip(panel["goal_state"], panel["goal_hand"], panel["goal_obj"], strict=True):
            set_goal_state(env, state, hand, obj)
            restored.append(state_feature(task, env, state))
        goals = np.stack(restored)
    else:
        with np.load(test, allow_pickle=False) as source:
            goals = source["state"][panel["grow"]]
    count = len(goals) if first is None else min(first, len(goals))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        for first_pair in range(0, count, batch):
            end = min(first_pair + batch, count)
            cut = slice(first_pair, end)
            environments = envs[:end - first_pair]
            hand_goal, object_goal = panel["goal_hand"][cut], panel["goal_obj"][cut]
            goal_feat = torch.as_tensor(((goals[cut] - mean) / scale)[:, :GOAL_DIM], dtype=torch.float32, device=device)
            for env, state in zip(environments, panel["start_state"][cut], strict=True):
                env.set_state(state)

            def errors():
                return (np.linalg.norm(np.stack([e.hand() for e in environments]) - hand_goal, axis=-1),
                        np.linalg.norm(np.stack([e.obj() for e in environments]) - object_goal, axis=-1))

            initial_hand, initial_obj = errors()
            hit = np.zeros(len(environments), bool)
            first_hit = np.full(len(environments), -1)
            min_hand, min_obj = initial_hand.copy(), initial_obj.copy()
            for step in range(BUDGET):
                block = step % (5 * FRAMESKIP)
                if block == 0:
                    feature = np.stack([state_feature(task, env, env.get_state()) for env in environments])
                    start = torch.as_tensor((feature - mean) / scale, dtype=torch.float32, device=device)
                    plan = state_cem(model, start, goal_feat, proposal, 42 + first_pair + 1000 * (step // 25),
                                     samples, iterations)
                    actions = plan.reshape(len(environments), -1, action_dim).cpu().numpy().astype(np.float64) * ast + am
                for env, action in zip(environments, np.clip(actions[:, block], -1, 1), strict=True):
                    env.step(action)
                hand, obj = errors()
                reached = (hand <= HAND_TOLERANCE) & (obj <= OBJECT_TOLERANCE[task])
                first_hit[reached & ~hit] = step + 1
                hit |= reached
                min_hand, min_obj = np.minimum(min_hand, hand), np.minimum(min_obj, obj)
            for j,k in enumerate(range(first_pair,end)):
                stream.write(json.dumps(dict(k=k, ep=int(panel["ep"][k]), t=int(panel["t"][k]), success=bool(hit[j]),
                                             first=int(first_hit[j]), err_hand0=float(initial_hand[j]), err_obj0=float(initial_obj[j]),
                                             err_hand=float(hand[j]), err_obj=float(obj[j]), min_hand=float(min_hand[j]),
                                             min_obj=float(min_obj[j]), runaway=bool(hand[j] > max(0.1, 2*initial_hand[j])))) + "\n")
            stream.flush()
