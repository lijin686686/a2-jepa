"""Action-effect magnitude, direction, and candidate ranking."""

import csv
import json

import numpy as np

from .protocol import ACTION_DIMS, ARMS, HAND_TOLERANCE, OBJECT_TOLERANCE, SPLITS, TASKS

ROOTS = 100
CANDIDATES = 32
STEPS = 25
COHORT = {
    "push": (3072, 3073, 3074, 3076), "drawer": (3072, 3073, 3074, 3075, 3076),
    "pick-place": (3072, 3073, 3074), "plate-slide": (3072, 3073, 3075),
    "bin-pick": (3072, 3074, 3076), "window": (3072, 3075, 3076),
    "door-lock": (3072, 3073, 3076),
}
MASKS = {
    "base": np.arange(ROOTS), "effector-only": np.arange(ROOTS, 2*ROOTS),
    "object-reverse": np.arange(2*ROOTS, 3*ROOTS),
    "shifted": np.arange(ROOTS, 3*ROOTS),
}
METRICS = ("ratio", "cosine", "hit", "chance")


def standardizer(path):
    data = json.loads(path.read_text())
    return np.array(data["mean"]), np.array(data["scale"])


def candidate_pool(task, split, index, expert, excitation):
    noise = np.random.default_rng([888, split, index]).standard_normal(
        (CANDIDATES, STEPS, ACTION_DIMS[task])
    )
    a = expert[0] + expert[1] * noise[:16]
    b = excitation[0] + excitation[1] * noise[16:]
    return np.clip(np.concatenate([a, b]), -1, 1)


def prepare_candidates(task, pairs_directory, tests_directory, expert_scaler, excitation_scaler, output,
                       roots=ROOTS):
    import h5py
    import hdf5plugin  # noqa: F401

    from .collect import pixel_dataset
    from .protocol import make_environment

    if not 1 <= roots <= ROOTS:
        raise ValueError("Specify between one and 100 roots per split.")
    expert, excitation = standardizer(expert_scaler), standardizer(excitation_scaler)
    env = make_environment(task)
    count = roots * len(SPLITS)
    with h5py.File(output, "x") as dest:
        frames = pixel_dataset(dest, count * CANDIDATES)
        starts = dest.create_dataset("starts", shape=(count, 224, 224, 3), dtype=np.uint8)
        goals = dest.create_dataset("goals", shape=starts.shape, dtype=np.uint8)
        candidate = dest.create_dataset("candidates", shape=(count, CANDIDATES, STEPS, ACTION_DIMS[task]),
                                        dtype=np.float32)
        cost = dest.create_dataset("cost", shape=(count, CANDIDATES), dtype=np.float64)
        for si, split in enumerate(SPLITS):
            with np.load(pairs_directory / f"{split}.npz", allow_pickle=False) as panel, \
                    h5py.File(tests_directory / f"{split}.h5") as test:
                if len(panel["ep"]) < roots:
                    raise ValueError(f"The {split} panel has fewer than {roots} roots.")
                for k in range(roots):
                    row = si * roots + k
                    actions = candidate_pool(task, si, k, expert, excitation)
                    starts[row] = test["pixels"][panel["row"][k]]
                    goals[row] = test["pixels"][panel["grow"][k]]
                    candidate[row] = actions
                    for j, sequence in enumerate(actions):
                        env.set_state(panel["start_state"][k])
                        for action in sequence:
                            env.step(action)
                        cost[row, j] = (
                            np.linalg.norm(env.hand() - panel["goal_hand"][k]) / HAND_TOLERANCE
                            + np.linalg.norm(env.obj() - panel["goal_obj"][k]) / OBJECT_TOLERANCE[task]
                        )
                        frames[row * CANDIDATES + j] = env.render()


def score_candidates(checkpoint, model_scaler, candidates, output, device):
    import h5py
    import hdf5plugin  # noqa: F401
    import torch

    from .evaluate import image_transform, load_checkpoint

    model = load_checkpoint(checkpoint).to(device).eval().requires_grad_(False)
    model.interpolate_pos_encoding = True
    transform = image_transform()
    mean, scale = standardizer(model_scaler)

    def images(pixels):
        return torch.stack([transform(torch.from_numpy(x).permute(2, 0, 1)) for x in pixels]).to(device)

    def embed(pixels):
        return model.encode({"pixels": images(pixels)[:, None]})["emb"][:, 0].float().cpu().numpy()

    with h5py.File(candidates) as data, torch.no_grad():
        outputs = {key: [] for key in METRICS}
        goal_latents = np.concatenate([embed(data["goals"][start:start+128])
                                       for start in range(0, len(data["goals"]), 128)])
        for start in range(0, len(data["starts"]), 8):
            end = min(start + 8, len(data["starts"]))
            count = end - start
            actions = data["candidates"][start:end].astype(np.float64)
            blocks = ((actions - mean) / scale).reshape(count, CANDIDATES, 5, -1)
            image = images(data["starts"][start:end])
            info = {"pixels": image[:, None, None].expand(count, CANDIDATES, 1, *image.shape[1:])}
            prediction = model.rollout(info, torch.from_numpy(blocks.astype(np.float32)).to(device))
            predicted = prediction["predicted_emb"][:, :, -1].float().cpu().numpy()
            parts = [embed(data["pixels"][offset:min(end*CANDIDATES, offset+128)])
                     for offset in range(start*CANDIDATES, end*CANDIDATES, 128)]
            actual = np.concatenate(parts).reshape(count, CANDIDATES, -1)
            goals = goal_latents[start:end]
            predicted_delta = predicted[:, :16] - predicted[:, 16:]
            true_delta = actual[:, :16] - actual[:, 16:]
            predicted_norm = np.linalg.norm(predicted_delta, axis=-1)
            true_norm = np.linalg.norm(true_delta, axis=-1)
            ratio = np.divide(predicted_norm, true_norm, out=np.full(true_norm.shape, np.nan), where=true_norm>0)
            cosine = (predicted_delta*true_delta).sum(axis=-1)/(predicted_norm*true_norm+1e-12)
            scores = ((predicted-goals[:, None])**2).sum(axis=-1)
            cost = data["cost"][start:end]
            minimum = cost.min(axis=-1)
            hit = cost[np.arange(count), scores.argmin(axis=-1)] == minimum
            chance = (cost == minimum[:, None]).mean(axis=-1)
            for name, value in zip(METRICS, (ratio, cosine, hit, chance), strict=True):
                outputs[name].append(value)
    with output.open("xb") as stream:
        np.savez(stream, **{key: np.concatenate(values) for key, values in outputs.items()})


def summarize_responses(results, output):
    rng = np.random.default_rng(6060)
    all_rows = []
    for task in TASKS:
        seeds = COHORT[task]
        if task == "bin-pick":
            continuation = np.random.default_rng(6060)
            continuation.bit_generator.state = rng.bit_generator.state
        panels = {}
        for seed in seeds:
            for arm in ARMS:
                with np.load(results / task / str(seed) / f"{arm}.npz", allow_pickle=False) as data:
                    panels[seed, arm] = {key: data[key] for key in METRICS}
        for label, cohort in (("pooled", seeds), *((str(seed), (seed,)) for seed in seeds)):
            for split, ids in MASKS.items():
                picks = rng.integers(len(cohort), size=(2000, len(cohort), 1))
                roots = rng.integers(len(ids), size=(2000, len(cohort), len(ids)))
                for arm in ARMS:
                    for metric in (*METRICS, "cosine-mean"):
                        source = "cosine" if metric == "cosine-mean" else metric
                        values = np.stack([panels[seed, arm][source][ids] for seed in cohort])
                        samples = values[picks, roots].reshape(2000, len(cohort), -1)
                        if metric in ("ratio", "cosine"):
                            point = np.nanmedian(values, axis=(1, 2)).mean()
                            draws = np.nanmedian(samples, axis=-1).mean(axis=-1)
                        else:
                            point = values.mean()
                            draws = samples.mean(axis=(1, 2))
                        low, high = np.nanquantile(draws, [0.025, 0.975])
                        all_rows.append(dict(task=task, split=split, arm=arm, metric=metric, cohort=label,
                                             seeds=len(cohort), estimate=float(point), low=float(low), high=float(high)))
        if task == "bin-pick":
            # Preserve the draw stream used for the Window and Door-lock panels.
            rng = continuation
            for size in (2, 1, 1):
                for ids in MASKS.values():
                    rng.integers(size, size=(2000, size, 1))
                    rng.integers(len(ids), size=(2000, size, len(ids)))
    with output.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
