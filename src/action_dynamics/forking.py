"""Reset-based forking with a fixed simulation interaction budget."""

import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from .protocol import IMAGE_SIZE, make_environment

TASK_IDS = {"push": 0, "drawer": 1}
FORK_WEIGHTS = {"push": 1.0, "drawer": 0.1}
BRANCH_SHARDS = 96


def restore_environment(env, wrapper_state, integration_state):
    import mujoco

    env.set_state(wrapper_state)
    mujoco.mj_setState(env.m, env.d, integration_state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(env.m, env.d)


def render_branches(job):
    import h5py
    import hdf5plugin  # noqa: F401
    import mujoco

    task, dataset, frames_path, indices, rows, mean, scale, sigma = job
    env = make_environment(task)
    selector = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(env.m, selector))
    frames = np.load(frames_path, mmap_mode="r+")
    outcomes = []
    with h5py.File(dataset, "r") as source:
        for index, row in zip(indices, rows, strict=True):
            commands = source["action"][row - 10:row + 5].astype(np.float64)
            nominal = commands[10:]
            delta = sigma * np.random.default_rng([7071, TASK_IDS[task], 0, int(row)]).standard_normal(nominal.shape)
            perturbed = np.clip(nominal + delta, -1, 1)
            for i, offset in enumerate((-10, -5, 0)):
                frames[index, i] = source["pixels"][row + offset]
            env.set_state(source["state"][row])
            wrapper = env.get_state()
            mujoco.mj_getState(env.m, env.d, integration, selector)
            ends = []
            for j, actions in enumerate((nominal, perturbed), 3):
                restore_environment(env, wrapper, integration)
                for action in actions:
                    env.step(action)
                frames[index, j] = env.render()
                ends.append(np.concatenate([env.hand(), np.ravel(env.obj())]))
            blocks = (commands[:5], commands[5:10], nominal, perturbed)
            normalized = np.stack([((actions - mean) / scale).reshape(-1) for actions in blocks])
            outcomes.append((index, normalized, *ends))
    frames.flush()
    return outcomes


def collect_forks(task, expert, scaler, output, episodes=2400, pairs=12000, workers=1):
    import h5py

    settings = json.loads(scaler.read_text())
    sigma = np.asarray(json.loads(Path(__file__).with_name("noise.json").read_text())[task], float)
    with h5py.File(expert, "r") as source:
        ep, step, lengths = (source[key][:] for key in ("episode_idx", "step_idx", "ep_len"))
    eligible = np.flatnonzero((ep < episodes) & (step >= 10) & (step + 5 <= lengths[ep] - 1))
    rng = np.random.default_rng([7070, TASK_IDS[task], 0, episodes, pairs])
    rows = np.sort(rng.choice(eligible, pairs, replace=False))
    output.mkdir(parents=True, exist_ok=False)
    frames = output / "frames.npy"
    np.lib.format.open_memmap(frames, mode="w+", dtype=np.uint8, shape=(pairs,5,IMAGE_SIZE,IMAGE_SIZE,3)).flush()
    # Each shard starts with a fresh simulator. Preserve its rows across worker counts.
    groups = [group for group in np.array_split(np.arange(pairs), BRANCH_SHARDS) if len(group)]
    jobs = [(task, expert, frames, g, rows[g], np.asarray(settings["mean"]), np.asarray(settings["scale"]), sigma)
            for g in groups]
    if workers == 1:
        records = [record for job in jobs for record in render_branches(job)]
    else:
        with get_context("spawn").Pool(workers) as pool:
            records = [record for part in pool.imap_unordered(render_branches,jobs) for record in part]
    records.sort(key=lambda row: row[0])
    _, actions, nominal, perturbed = zip(*records, strict=True)
    np.savez(output / "branches.npz", rows=rows, action=np.asarray(actions,dtype=np.float32),
             nominal=nominal, perturbed=perturbed, episodes=np.int64(episodes))


def lookback_head(dim):
    return torch.nn.Sequential(torch.nn.Linear(2 * dim, 2048), torch.nn.LayerNorm(2048),
                               torch.nn.GELU(), torch.nn.Linear(2048, dim))


class ForkObjective:
    def __init__(self, path, weight):
        self.path, self.weight = path, weight
        self.frames = None

    def load(self):
        self.frames = np.load(self.path / "frames.npy", mmap_mode="r", allow_pickle=False)
        with np.load(self.path / "branches.npz", allow_pickle=False) as branches:
            self.actions = branches["action"]
        self.rng = np.random.default_rng()

    def __call__(self, model, output, embeddings, action_embeddings, preprocessor):
        if self.frames is None:
            self.load()
        actions = action_embeddings[:, :3]
        look = model.aux_look
        first = look(torch.cat([embeddings[:, 1:], actions], -1)) - embeddings[:, :3]
        second = look(torch.cat([embeddings[:, 2:], actions[:, 1:]], -1)) - embeddings[:, 1:3]
        output["look_loss"] = first.pow(2).mean() + second.pow(2).mean()
        indices = np.sort(self.rng.choice(len(self.actions), min(128, len(self.actions)), replace=False))
        raw_pixels = torch.from_numpy(np.ascontiguousarray(self.frames[indices]))
        raw_pixels = raw_pixels.to(embeddings.device, non_blocking=True).permute(0,1,4,2,3).contiguous()
        blocks = self.actions[indices]
        blocks = torch.from_numpy(np.concatenate([blocks, np.zeros_like(blocks[:, :1])], 1)).to(embeddings.device)
        pixels = preprocessor({"pixels": raw_pixels})["pixels"].as_subclass(torch.Tensor)
        result = model.encode({"pixels": pixels, "action": blocks})
        z, ae = result["emb"], result["act_emb"]
        nominal = model.predict(z[:, :3], ae[:, :3])[:, -1]
        perturbed = model.predict(z[:, :3], torch.cat([ae[:, :2], ae[:, 3:4]], 1))[:, -1]
        output["fork_loss"] = ((nominal - perturbed) - (z[:, 3] - z[:, 4]).detach()).pow(2).mean()
        output["loss"] = output["loss"] + self.weight * output["fork_loss"]
        output["loss"] = output["loss"] + output["look_loss"]
