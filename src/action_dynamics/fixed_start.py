"""Repeat expert or excited five-step action blocks from paired expert states."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .collect import pixel_dataset
from .protocol import make_environment
from .scaler import fit

BLOCK = 5
CLIP = 20
HISTORY = 2 * BLOCK
OBSERVED_ACTIONS = HISTORY + BLOCK
TASK_INDEX = {"push": 0, "drawer": 1}
RECIPES = ("fixed-start-expert", "fixed-start-excitation")


def sample_roots(source, task, count):
    lengths = source["ep_len"][:].astype(np.int64)
    offsets = source["ep_offset"][:].astype(np.int64)
    candidates = np.concatenate([
        offset + np.arange(HISTORY, length - BLOCK, dtype=np.int64)
        for offset, length in zip(offsets, lengths, strict=True) if length > HISTORY + BLOCK
    ])
    rng = np.random.default_rng([261202, TASK_INDEX[task]])
    return np.sort(rng.choice(candidates, count, replace=False))


def fixed_start(task, expert, excitation, output, count=60000):
    import h5py
    import hdf5plugin  # noqa: F401

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / f"{name}.{suffix}" for name in RECIPES for suffix in ("h5", "json")]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    with h5py.File(excitation, "r") as excited:
        sigma = np.asarray(json.loads(excited.attrs["args"])["sigma"], dtype=np.float64)
        if count == 60000 and len(excited["action"]) != count * BLOCK:
            raise ValueError("Excitation data and fixed-start branch budgets differ.")

    from contextlib import ExitStack

    env = make_environment(task)
    import mujoco
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    full = np.empty(mujoco.mj_stateSize(env.m, spec))
    with TemporaryDirectory(prefix="fixed-start-", dir=output) as staging, h5py.File(expert, "r") as source:
        roots = sample_roots(source, task, count)
        if sigma.shape != source["action"].shape[1:] or not np.isfinite(sigma).all() or np.any(sigma < 0):
            raise ValueError("Excitation scales do not match the expert action dimensions.")
        with ExitStack() as stack:
            files = [stack.enter_context(h5py.File(Path(staging) / f"{name}.h5", "x")) for name in RECIPES]
            for file in files:
                pixel_dataset(file, count * CLIP)
                file.create_dataset("action", (count * CLIP, len(sigma)), "f4", fillvalue=np.nan)
                file["ep_len"] = np.full(count, CLIP, dtype=np.int32)
                file["ep_offset"] = CLIP * np.arange(count, dtype=np.int64)
                file["root_rows"] = roots
            for i, root in enumerate(roots):
                nominal = source["action"][root-HISTORY:root+BLOCK].astype(np.float64)
                if not np.isfinite(nominal).all() or np.abs(nominal).max() > 1:
                    raise ValueError(f"Invalid expert action at row {root}.")
                state = source["state"][root]
                mujoco.mj_resetData(env.m, env.d)
                env.set_state(state)
                wrap_state = env.get_state()
                mujoco.mj_getState(env.m, env.d, full, spec)
                np.testing.assert_allclose(wrap_state, state, atol=1e-8, rtol=0)

                rng = np.random.default_rng([261203, TASK_INDEX[task], int(root)])
                perturbed = nominal.copy()
                perturbed[HISTORY:] = np.clip(
                    nominal[HISTORY:] + rng.standard_normal((BLOCK, len(sigma))) * sigma, -1, 1
                )
                offset = i * CLIP
                start_frames = source["pixels"][root-HISTORY:root+1:BLOCK]
                for file, actions in zip(files, (nominal, perturbed), strict=True):
                    env.set_state(wrap_state)
                    mujoco.mj_setState(env.m, env.d, full, spec)
                    mujoco.mj_forward(env.m, env.d)
                    np.testing.assert_array_equal(env.get_state(), wrap_state)
                    for action in actions[HISTORY:].astype(np.float32):
                        env.step(action)
                    file["pixels"][offset:offset+HISTORY+1:BLOCK] = start_frames
                    file["pixels"][offset+OBSERVED_ACTIONS] = env.render()
                    file["action"][offset:offset+OBSERVED_ACTIONS] = actions
            for recipe, file in zip(RECIPES, files, strict=True):
                actions = file["action"][:]
                values = fit(actions[np.isfinite(actions).all(axis=1)])
                (Path(staging) / f"{recipe}.json").write_text(json.dumps(values) + "\n")
        for target in paths:
            (Path(staging) / target.name).rename(target)
