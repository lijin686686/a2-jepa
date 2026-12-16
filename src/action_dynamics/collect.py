"""Collect scripted or open-loop episodes into stable-worldmodel HDF5."""

import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .protocol import (
    EPISODE_LENGTHS, IMAGE_SIZE, OU_TASKS, SHUFFLE_INDEX, make_environment, scripted_episode,
)

COLUMNS = ("action", "expert_action", "state", "hand", "obj")


def shuffled_actions(actions, task, episodes, length):
    pool = actions.reshape(-1, 5, actions.shape[-1])
    order = np.random.default_rng([8009, SHUFFLE_INDEX[task]]).permutation(len(pool))
    needed = episodes * (length // 5)
    if len(pool) < needed:
        raise ValueError(f"Replay needs {needed} blocks, but the source has {len(pool)}.")
    return pool[order[:needed]].reshape(episodes, length, -1)


def open_loop_episode(env, source, episode_seed, render, blocks=None):
    policy, meta = env.reset("base", np.random.default_rng(episode_seed))
    initial_object = env.obj()
    rng = np.random.default_rng([8008, episode_seed])
    values = {key: [] for key in COLUMNS}
    frames = []
    x = None
    for step in range(EPISODE_LENGTHS[env.task]):
        if render:
            frames.append(env.render())
        values["state"].append(env.get_state())
        values["hand"].append(env.hand())
        values["obj"].append(env.obj())
        expert = np.asarray(policy(env.obs()), np.float32)
        values["expert_action"].append(expert.copy())
        if source == "ou":
            x = np.zeros_like(expert, dtype=np.float64) if x is None else x
            x = (1 - 0.15) * x + 0.263 * rng.standard_normal(expert.shape)
            action = np.clip(x, -1, 1)
        else:
            action = blocks[step]
        values["action"].append(np.asarray(action, np.float32))
        env.step(action)
    result = {key: np.stack(column).astype(np.float64 if key == "state" else np.float32)
              for key, column in values.items()}
    meta["mode"] = source
    meta["obj_moved"] = float(np.abs(np.stack(values["obj"]) - initial_object).max())
    result["meta"] = meta
    if render:
        result["pixels"] = np.stack(frames)
    return result


def pixel_dataset(file, rows):
    import hdf5plugin

    shape = (IMAGE_SIZE, IMAGE_SIZE, 3)
    return file.create_dataset(
        "pixels", (rows, *shape), np.uint8, chunks=(1, *shape), **hdf5plugin.Zstd(clevel=3)
    )


def collect_shard(job):
    import h5py

    task, split, source, episodes, seed, sigma, render, replay, filename = job
    length = EPISODE_LENGTHS[task]
    env = make_environment(task, renderer=render)
    with h5py.File(filename, "w") as file:
        pixels = pixel_dataset(file, len(episodes) * length) if render else None
        columns = {key: [] for key in COLUMNS}
        metadata = []
        for row, episode in enumerate(episodes):
            episode_seed = seed + episode
            if source in ("ou", "shuffled"):
                result = open_loop_episode(
                    env, source, episode_seed, render, None if replay is None else replay[row]
                )
            else:
                result = scripted_episode(env, split, np.random.default_rng(episode_seed), sigma, render)
            if render:
                pixels[row * length:(row + 1) * length] = result["pixels"]
            for key in COLUMNS:
                columns[key].append(result[key])
            metadata.append({"e": episode, **result["meta"]})
        for key, values in columns.items():
            file[key] = np.concatenate(values)
        file.attrs["meta"] = json.dumps(metadata)
    return filename


def write_index(file, lengths):
    file["ep_len"] = lengths.astype(np.int32)
    file["ep_offset"] = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)[:-1]])
    file["episode_idx"] = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
    file["step_idx"] = np.concatenate([np.arange(length, dtype=np.int64) for length in lengths])


def merge_shards(paths, output, lengths, render, args):
    import h5py

    with h5py.File(output, "w") as dest, h5py.File(paths[0], "r") as first:
        total = int(lengths.sum())
        pixels = pixel_dataset(dest, total) if render else None
        for key in COLUMNS:
            dest.create_dataset(key, shape=(total, *first[key].shape[1:]), dtype=first[key].dtype)
        metadata = []
        offset = 0
        for path in paths:
            with h5py.File(path, "r") as shard:
                rows = shard["action"].shape[0]
                for key in COLUMNS:
                    dest[key][offset:offset + rows] = shard[key][:]
                if render:
                    for i in range(rows):
                        mask, chunk = shard["pixels"].id.read_direct_chunk((i, 0, 0, 0))
                        pixels.id.write_direct_chunk((offset + i, 0, 0, 0), chunk, mask)
                metadata.extend(json.loads(shard.attrs["meta"]))
                offset += rows
        write_index(dest, lengths)
        dest.attrs["meta"] = json.dumps(metadata)
        dest.attrs["args"] = json.dumps(args)


def collect(task, source, split, episodes, seed, output, sigma=None, workers=1, render=True, replay=None):
    import h5py

    if episodes < 1 or workers < 1:
        raise ValueError("Episode count and worker count must be positive.")
    supported = {"ou": OU_TASKS, "shuffled": SHUFFLE_INDEX}
    if source in supported and task not in supported[source]:
        raise ValueError(f"{source} collection supports {', '.join(supported[source])}.")
    if source != "excitation" and sigma is not None:
        raise ValueError("Only excitation collection takes a noise scale.")
    if source == "excitation" and sigma is None:
        raise ValueError("Excitation collection requires a noise scale.")
    length = EPISODE_LENGTHS[task]
    blocks = None
    if source == "shuffled":
        if replay is None:
            raise ValueError("Shuffled replay needs an excitation dataset.")
        with h5py.File(replay, "r") as data:
            if not (data["ep_len"][:] == length).all():
                raise ValueError("Source episode length does not match the task.")
            blocks = shuffled_actions(data["action"][:], task, episodes, length)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    chunks = [chunk for chunk in np.array_split(np.arange(episodes), workers * 4) if len(chunk)]
    with TemporaryDirectory(prefix="collection-", dir=output.parent) as temporary:
        staging = Path(temporary)
        jobs = [
            (task, split, source, chunk.tolist(), seed, sigma, render,
             None if blocks is None else blocks[chunk], staging / f"shard-{i}.h5")
            for i, chunk in enumerate(chunks)
        ]
        with get_context("spawn").Pool(workers) as pool:
            paths = list(pool.imap(collect_shard, jobs))
        temp_output = staging / "dataset.h5"
        merge_shards(paths, temp_output, np.full(episodes, length), render,
                     dict(task=task, source=source, split=split, episodes=episodes, seed=seed, sigma=sigma))
        temp_output.rename(output)
