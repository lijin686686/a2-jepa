"""Frozen LeWM encoder and direct INTACT action-head adapter."""

import json

import numpy as np
import torch

from .evaluate import BUDGET, image_transform, load_checkpoint
from .protocol import ACTION_DIMS, HAND_TOLERANCE, OBJECT_TOLERANCE, make_environment

FRAMESKIP, CLIP_FRAMES, PLAN_BLOCKS = 5, 8, 5


def scale_values(path):
    values = json.loads(path.read_text())
    return np.asarray(values["mean"], np.float32), np.asarray(values["scale"], np.float32)


def prepare_model(checkpoint, device):
    model = load_checkpoint(checkpoint).to(device).eval().requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model


@torch.no_grad()
def encode_pixels(model, transform, pixels, device):
    images = torch.stack([transform(pixel) for pixel in pixels]).to(device)[:, None]
    return model.encode({"pixels": images})["emb"][:, -1].float()


def encode(checkpoint, dataset, output, device):
    import h5py
    import hdf5plugin  # noqa: F401

    model, transform = prepare_model(checkpoint, device), image_transform()
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dataset, "r") as source:
        images = source["pixels"]
        embeddings = np.zeros((len(images), 192), np.float16)
        for start in range(0, len(images), 512):
            chunk = images[start:start + 512]
            embeddings[start:start + len(chunk)] = encode_pixels(model, transform, chunk, device).cpu().numpy()
    with output.open("xb") as stream:
        np.save(stream, embeddings)


class ActionHead(torch.nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        from module import Embedder, IntentActionActor

        dim = FRAMESKIP * action_dim
        self.emb = Embedder(input_dim=dim, emb_dim=192)
        self.actor = IntentActionActor(embed_dim=192, action_emb_dim=192, action_dim=dim,
                                       hidden_dim=1024, depth=3)

    def nll(self, state, intent, previous, target):
        mean, log_scale = self.actor(state, intent, self.emb(previous))
        return (0.5 * ((target - mean).square() * torch.exp(-2 * log_scale) + 2 * log_scale)).mean(-1)

    def losses(self, states, action, previous):
        current, following = states[:, :-1], states[:, 1:]
        target, previous = action[:, :-1], previous[:, :-1]
        local = self.nll(current, following - current, previous, target).mean()
        goal = self.nll(current, states[:, -1:].expand_as(current) - current, previous, target).mean()
        return local, goal

    def mean(self, state, intent, previous):
        return self.actor(state, intent, self.emb(previous[:, None])[:, 0])[0]


class Clips:
    def __init__(self, embeddings, action, offsets, lengths, episodes, scaler, device):
        mean, scale = scaler
        self.embeddings = torch.as_tensor(embeddings, device=device, dtype=torch.float32)
        self.action = torch.from_numpy((action - mean) / scale).to(device)
        self.pad = torch.from_numpy(-mean / scale).to(device)
        self.device = device
        span = CLIP_FRAMES * FRAMESKIP
        windows = [np.arange(lengths[ep] - span + 1) for ep in episodes if lengths[ep] >= span]
        offsets = [offsets[ep] for ep in episodes if lengths[ep] >= span]
        if not offsets:
            raise ValueError("Every train and validation partition needs a complete clip.")
        self.global_rows = torch.as_tensor(np.concatenate([start + w for start, w in zip(offsets, windows)]),
                                           device=device)
        self.local_rows = torch.as_tensor(np.concatenate(windows), device=device)

    def batches(self, size, seed=None):
        n = len(self.global_rows)
        if seed is None:
            order = torch.arange(n, device=self.device)
        else:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            order = torch.randperm(n, generator=generator, device=self.device)
        frames = FRAMESKIP * torch.arange(CLIP_FRAMES, device=self.device)
        raw_rows = torch.arange(CLIP_FRAMES * FRAMESKIP, device=self.device)
        previous_rows = torch.arange(-FRAMESKIP, 0, device=self.device)
        stop = n if seed is None else n - (size - 1)
        for start in range(0, stop, size):
            global_row = self.global_rows[order[start:start + size]][:, None]
            local_row = self.local_rows[order[start:start + size]][:, None]
            states = self.embeddings[global_row + frames]
            actions = self.action[global_row + raw_rows].reshape(len(global_row), CLIP_FRAMES, -1)
            before = self.action[(global_row + previous_rows).clamp_min(0)]
            before = torch.where((previous_rows >= -local_row)[..., None], before, self.pad[None, None])
            previous = torch.cat((before.reshape(len(global_row), 1, -1), actions[:, :-1]), 1)
            yield states, actions, previous


def train(embeddings, dataset, scaler, output, seed, epochs, batch, device):
    import h5py
    import hdf5plugin  # noqa: F401

    torch.manual_seed(seed)
    with h5py.File(dataset, "r") as source:
        actions, lengths, offsets = source["action"][:].astype(np.float32), source["ep_len"][:], source["ep_offset"][:]
    latent = np.load(embeddings, allow_pickle=False)
    if latent.shape != (len(actions), 192):
        raise ValueError("The training dataset and encoded frame rows differ.")
    episodes = np.random.default_rng(2027).permutation(len(lengths))
    n_val = int(round(0.1 * len(lengths)))
    args = latent, actions, offsets, lengths
    scales = scale_values(scaler)
    train_set = Clips(*args, np.sort(episodes[n_val:]), scales, device)
    val_set = Clips(*args, np.sort(episodes[:n_val]), scales, device)
    head = ActionHead(actions.shape[1]).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-3)
    output.parent.mkdir(parents=True, exist_ok=True)
    best, stale = 1e9, 0
    for epoch in range(epochs):
        head.train()
        total, updates = 0.0, 0
        for tensors in train_set.batches(batch, seed=seed + epoch):
            local, goal = head.losses(*tensors)
            loss = 0.10 * local + 0.05 * goal
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optim.step()
            total += float(loss)
            updates += 1
        if not updates:
            raise ValueError("The training dataset has fewer eligible clips than one batch.")
        head.eval()
        val_local, val_goal, count = 0.0, 0.0, 0
        with torch.no_grad():
            for tensors in val_set.batches(1024):
                local, goal = head.losses(*tensors)
                rows = len(tensors[0])
                val_local += float(local) * rows
                val_goal += float(goal) * rows
                count += rows
        val_local, val_goal = val_local / count, val_goal / count
        print(json.dumps(dict(epoch=epoch, train=total / updates, val_local=val_local, val_goal=val_goal)))
        if val_goal < best:
            best, stale = val_goal, 0
            torch.save(dict(model=head.state_dict(), epoch=epoch, val_goal=val_goal), output)
        else:
            stale += 1
            if stale >= 3:
                break


@torch.no_grad()
def plan_actions(model, head, current, goal, history, head_scaler, world_scaler, device):
    mean, scale = head_scaler
    world_mean, world_scale = (np.tile(value, FRAMESKIP) for value in world_scaler)
    mean_block, scale_block = np.tile(mean, FRAMESKIP), np.tile(scale, FRAMESKIP)
    previous = torch.as_tensor(((history - mean) / scale).reshape(len(history), -1), device=device)
    latents, actions, blocks = [current], [], []
    history_size = getattr(model.predictor, "num_frames", 3)
    for _ in range(PLAN_BLOCKS):
        current = latents[-1]
        action = head.mean(current, goal - current, previous)
        blocks.append(action)
        standardized = ((action.cpu().numpy() * scale_block + mean_block) - world_mean) / world_scale
        actions.append(torch.as_tensor(standardized, dtype=torch.float32, device=device))
        previous = action
        first = max(0, len(latents) - history_size)
        context = torch.stack(latents[first:], 1)
        action_context = model.action_encoder(torch.stack(actions[first:], 1))
        latents.append(model.predict(context, action_context)[:, -1])
    shape = (len(history), PLAN_BLOCKS, FRAMESKIP, len(mean))
    return (torch.stack(blocks, 1).cpu().numpy().reshape(shape) * scale + mean).reshape(len(history), -1, len(mean))


def rollout(task, model, head, transform, envs, renderer, panel, test, start, head_scaler, world_scaler, device):
    count, action_dim = len(envs), ACTION_DIMS[task]
    goal_pixels = [test["pixels"][int(row)] for row in panel["grow"]]
    goal = encode_pixels(model, transform, goal_pixels, device)
    hand_goal, object_goal = panel["goal_hand"], panel["goal_obj"]
    previous = np.zeros((count, FRAMESKIP, action_dim), np.float32)
    for j, (env, state) in enumerate(zip(envs, panel["start_state"], strict=True)):
        available = min(int(panel["t"][j]), FRAMESKIP)
        row = int(panel["row"][j])
        if available:
            previous[j, FRAMESKIP - available:] = test["action"][row - available:row]
        env.set_state(state)

    def errors():
        hand = np.stack([env.hand() for env in envs])
        obj = np.stack([env.obj() for env in envs])
        return np.linalg.norm(hand - hand_goal, axis=-1), np.linalg.norm(obj - object_goal, axis=-1)

    hand_start, obj_start = errors()
    hand_min, obj_min = hand_start.copy(), obj_start.copy()
    success, first = np.zeros(count, bool), np.full(count, -1)
    duration = FRAMESKIP * PLAN_BLOCKS
    for step in range(BUDGET):
        images = np.stack([env.render(via=renderer) for env in envs])
        if step % duration == 0:
            current = encode_pixels(model, transform, images, device)
            plan = plan_actions(model, head, current, goal, previous, head_scaler, world_scaler, device)
        actions = np.clip(plan[:, step % duration].astype(np.float64), -1, 1)
        for env, action in zip(envs, actions, strict=True):
            env.step(action)
        previous = np.concatenate((previous[:, 1:], actions[:, None].astype(np.float32)), axis=1)
        hand, obj = errors()
        hit = (hand <= HAND_TOLERANCE) & (obj <= OBJECT_TOLERANCE[task])
        first[hit & ~success] = step + 1
        success |= hit
        hand_min, obj_min = np.minimum(hand_min, hand), np.minimum(obj_min, obj)
    return [dict(k=start + j, ep=int(panel["ep"][j]), t=int(panel["t"][j]),
                 success=bool(success[j]), first=int(first[j]), err_hand0=float(hand_start[j]),
                 err_obj0=float(obj_start[j]), err_hand=float(hand[j]), err_obj=float(obj[j]),
                 min_hand=float(hand_min[j]), min_obj=float(obj_min[j]),
                 runaway=bool(hand[j] > max(0.10, 2 * hand_start[j]))) for j in range(count)]


def evaluate(task, checkpoint, head_weights, head_scaler, world_scaler, pairs, test, output, batch, first, device):
    import h5py
    import hdf5plugin  # noqa: F401

    model, transform = prepare_model(checkpoint, device), image_transform()
    head = ActionHead(ACTION_DIMS[task]).to(device).eval()
    head.load_state_dict(torch.load(head_weights, weights_only=True, map_location=device)["model"])
    head_scale, model_scale = scale_values(head_scaler), scale_values(world_scaler)
    with np.load(pairs, allow_pickle=False) as panel_file:
        panel = dict(panel_file)
    count = len(panel["ep"]) if first is None else min(first, len(panel["ep"]))
    envs = [make_environment(task, renderer=False) for _ in range(batch)]
    renderer = make_environment(task)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(test, "r") as source, output.open("x") as stream:
        if not np.allclose(source["state"][int(panel["row"][0])], panel["start_state"][0]):
            raise ValueError("The panel does not index the supplied test dataset.")
        for start in range(0, count, batch):
            stop = min(start + batch, count)
            block = {key: value[start:stop] for key, value in panel.items()}
            rows = rollout(task, model, head, transform, envs[:stop - start], renderer,
                           block, source, start, head_scale, model_scale, device)
            stream.writelines(json.dumps(row) + "\n" for row in rows)
            stream.flush()
