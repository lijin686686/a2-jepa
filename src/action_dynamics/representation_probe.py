"""Probe fitting, episode sufficient statistics and paired inference."""
import json
import time

import numpy as np

from .protocol import ARMS

SPLITS = ("base", "object-reverse", "effector-only")
SEEDS = (3072, 3073, 3074)
RNG = 20261209
BOOTSTRAPS = 2000
RIDGE = 10.0 ** np.arange(-6, 2)


def outer_and_folds(episode_splits):
    rng = np.random.default_rng(RNG)
    folds = np.full(len(episode_splits), -1, dtype=int)
    for split in SPLITS:
        ids = rng.permutation(np.flatnonzero(episode_splits == split))
        cutoff = int(np.floor(len(ids) * .7))
        if cutoff < 5 or cutoff == len(ids):
            raise ValueError(f"{split}: insufficient episodes for split and five folds")
        for fold, group in enumerate(np.array_split(ids[:cutoff], 5)):
            folds[group] = fold
    return folds


def moment(x, y, ids):
    x, y = x[ids], y[ids]
    return len(x), x.sum(0), y.sum(0), x.T @ x, x.T @ y


def ridge_path(stats, lambdas):
    n, xs, ys, xx, xy = stats
    mean, y_mean = xs / n, ys / n
    cov = xx / n - np.outer(mean, mean)
    scale = np.maximum(np.sqrt(np.maximum(cov.diagonal(), 0)), 1e-8)
    cov /= np.outer(scale, scale)
    rhs = (xy / n - np.outer(mean, y_mean)) / scale[:, None]
    eig, vec = np.linalg.eigh(cov)
    coeff = (vec @ ((vec.T @ rhs)[None] / (np.maximum(eig, 0)[None, :, None] + lambdas[:, None, None])))
    return coeff / scale[None, :, None], mean, y_mean


def ridge_predictions(x, y, fold, coordinates):
    # Training-only feature moments avoid refitting the same normal equations per target.
    x, y = x.astype(np.float64), y.astype(np.float64)
    all_train = moment(x, y, fold >= 0)
    errors = np.zeros((len(RIDGE), len(coordinates)))
    for k in range(5):
        val = fold == k
        fit = tuple(a - b for a, b in zip(all_train, moment(x, y, val), strict=True))
        coef, mean, y_mean = ridge_path(fit, RIDGE)
        residual = (x[val] - mean) @ coef + y_mean - y[val]
        for j, coord in enumerate(coordinates):
            errors[:, j] += (residual[:, :, coord] ** 2).sum(axis=(1, 2))
    chosen = len(RIDGE) - 1 - errors[::-1].argmin(axis=0)
    coef, mean, y_mean = ridge_path(all_train, RIDGE)
    pred = (x[fold == -1] - mean) @ coef + y_mean
    return [pred[k][:, c] for k, c in zip(chosen, coordinates, strict=True)], RIDGE[chosen].tolist()


def mlp_predictions(x, y, fold, device):
    import torch
    from torch import nn

    train = fold >= 0
    x_mu, y_mu = x[train].mean(0, dtype=np.float64), y[train].mean(0, dtype=np.float64)
    x_std = np.maximum(x[train].std(0, dtype=np.float64), 1e-8)
    y_std = y[train].std(0, dtype=np.float64)
    # Degenerate targets were removed using the shared training mask before fitting.
    x = torch.as_tensor((x - x_mu) / x_std, dtype=torch.float32, device=device)
    y = torch.as_tensor((y - y_mu) / y_std, dtype=torch.float32, device=device)
    torch.manual_seed(RNG)
    rng = np.random.default_rng(RNG)
    head = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, y.shape[1])).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    train_rows = np.flatnonzero(train)
    for _ in range(25):
        for batch in np.array_split(rng.permutation(train_rows), np.arange(512, len(train_rows), 512)):
            rows = torch.as_tensor(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            nn.functional.mse_loss(head(x[rows]), y[rows]).backward()
            optimizer.step()
    with torch.inference_mode():
        prediction = head(x[fold == -1]).cpu().numpy().astype(np.float64)
    return prediction * y_std + y_mu


def episode_stats(y, prediction, episode, count):
    center = y.astype(np.float64)
    # A shared numerical reference reduces cancellation for narrow physical coordinates.
    center -= center.mean(0)
    counts = np.bincount(episode, minlength=count)
    sums = np.stack([np.bincount(episode, weights=col, minlength=count) for col in center.T], axis=-1)
    y_sq = np.bincount(episode, weights=(center ** 2).sum(axis=1), minlength=count)
    sse = np.bincount(episode, weights=((y - prediction) ** 2).sum(axis=1), minlength=count)
    return {"n": counts.tolist(), "sum": sums.tolist(), "sum_sq": y_sq.tolist(), "sse": sse.tolist()}


def fit(z, data, device):
    t, t1 = data["t"], data["t1"]
    fold, episode = data["fold"], data["episode"]
    measured = {}
    for x, names in (
        (z[t], ("hand", "obj", "pose")),
        (np.concatenate((z[t], z[t1]), axis=1), ("delta_obj", "delta_hand", "action")),
    ):
        y_parts = []
        active, excluded = {}, {}
        offset = 0
        for name in names:
            if name not in data["targets"]:
                continue
            y = data["targets"][name]
            mask = y[fold >= 0].std(0, dtype=np.float64) > 1e-6
            if not mask.any():
                measured[name] = {"reason": "no varying training coordinate"}
                continue
            excluded[name] = np.flatnonzero(~mask).tolist()
            y_parts.append(y[:, mask])
            active[name] = slice(offset, offset + int(mask.sum()))
            offset += int(mask.sum())
        if not active:
            continue
        y = np.column_stack(y_parts)
        linear, lambdas = ridge_predictions(x, y, fold, list(active.values()))
        nonlinear = mlp_predictions(x, y, fold, device)
        for j, (name, col) in enumerate(active.items()):
            true = y[fold == -1, col]
            args = (episode[fold == -1], len(data["episode_splits"]))
            measured[name] = {
                "lambda": lambdas[j], "excluded": excluded[name],
                "ridge": episode_stats(true, linear[j], *args),
                "mlp": episode_stats(true, nonlinear[:, col], *args),
            }
    return measured


def bootstrap_draws(episode_splits, folds):
    rng = np.random.default_rng(0)
    seeds = rng.integers(0, len(SEEDS), (BOOTSTRAPS, len(SEEDS)))
    weights = np.zeros((BOOTSTRAPS, len(SEEDS), len(folds)), dtype=np.int16)
    for split in SPLITS:
        ids = np.flatnonzero((episode_splits == split) & (folds == -1))
        for b in range(BOOTSTRAPS):
            for i in range(len(SEEDS)):
                sample = rng.integers(0, len(ids), len(ids))
                weights[b, i, ids] = np.bincount(sample, minlength=len(ids))
    return seeds, weights


def scores(stats, weights):
    count = weights @ np.asarray(stats["n"], dtype=np.float64)
    sums = weights @ np.asarray(stats["sum"], dtype=np.float64)
    sst = weights @ np.asarray(stats["sum_sq"], dtype=np.float64) - (sums * sums).sum(-1) / count
    sse = weights @ np.asarray(stats["sse"], dtype=np.float64)
    return np.divide(-sse, sst, out=np.full(sst.shape, np.nan), where=sst > 1e-12 * count) + 1


def metric_draws(models, name, method, seed_draw, weights, folds):
    point, boot = [], []
    # The same draws are reused for each target and probe and across all arms.
    for seed in SEEDS:
        this_seed = []
        for arm in ARMS:
            model = models[seed, arm][name]
            if method not in model:
                return None
            this_seed.append(model[method])
        point.append([float(scores(m, (folds == -1).astype(float))) for m in this_seed])
        boot.append(np.stack([scores(m, weights.reshape(-1, len(folds))).reshape(seed_draw.shape)
                              for m in this_seed], axis=-1))
    sampled = np.stack(boot)[seed_draw, np.arange(BOOTSTRAPS)[:, None], np.arange(len(SEEDS))]
    return np.asarray(point).mean(axis=0), sampled.mean(axis=1)


def interval(point, draw):
    if not (np.isfinite(point) and np.isfinite(draw).all()):
        return None
    return [float(point), *np.percentile(draw, [2.5, 97.5]).tolist()]


def contrasts(point, draw):
    terms = {
        "expert": (1, 0, 0, 0),
        "expert-idm": (0, 1, 0, 0),
        "excitation": (0, 0, 1, 0),
        "excitation-idm": (0, 0, 0, 1),
        "joint-minus-expert": (-1, 0, 0, 1),
        "excitation-minus-expert": (-1, 0, 1, 0),
        "idm-on-expert": (-1, 1, 0, 0),
        "idm-on-excitation": (0, 0, -1, 1),
        "interaction": (1, -1, -1, 1),
    }
    return {name: interval(point @ coef, draw @ coef) for name, coef in terms.items()}


POSE_BODY = {"push": "obj", "pick-place": "obj", "bin-pick": "obj", "door-lock": "lock_link"}


def pose_labels(env, body, states):
    out = np.empty((len(states), 6), dtype=np.float32)
    for k, state in enumerate(states):
        env.set_state(state)
        matrix = env.d.body(body).xmat.reshape(3, 3)
        out[k] = matrix[:, :2].T.reshape(-1)
    if not np.isfinite(out).all():
        raise ValueError(f"{body}: invalid reconstructed orientations")
    return out


def trajectory_labels(h5, task, env):
    pixels = h5["pixels"]
    rows = len(pixels)
    if pixels.shape != (rows, 224, 224, 3) or pixels.dtype != np.uint8:
        raise ValueError(f"{h5.filename}: expected 224x224 RGB uint8")
    episode, step = h5["episode_idx"][:], h5["step_idx"][:]
    offset, length = h5["ep_offset"][:], h5["ep_len"][:]
    if (offset.ndim != 1 or length.shape != offset.shape or not (length >= 2).all()
            or not np.array_equal(offset, np.r_[0, np.cumsum(length[:-1])])
            or length.sum() != rows or not np.array_equal(episode, np.repeat(np.arange(len(length)), length))
            or not np.array_equal(step, np.arange(rows) - offset[episode])):
        raise ValueError(f"noncontiguous episode index or step: {h5.filename}")
    h, o, actions, state = (h5[name][:] for name in ("hand", "obj", "action", "state"))
    if any(len(a) != rows or a.ndim != 2 or not np.isfinite(a).all() for a in (h, o, actions, state)):
        raise ValueError(f"invalid trajectory states or actions: {h5.filename}")
    if np.abs(actions).max() > 1.000001:
        raise ValueError(f"actions outside executed action box: {h5.filename}")
    t = np.flatnonzero((episode[:-1] == episode[1:]) & (step[1:] == step[:-1] + 1))
    targets = {"hand": h[t], "obj": o[t], "delta_obj": o[t + 1] - o[t], "delta_hand": h[t + 1] - h[t],
               "action": actions[t]}
    if env is not None:
        targets["pose"] = pose_labels(env, POSE_BODY[task], state[t])
    return t, episode[t], len(length), targets, rows


def collect_dataset(task, paths, env):
    import h5py
    import hdf5plugin  # noqa: F401

    row_offset = 0
    ep_offset = 0
    time_indices, episodes, split_ids, pieces, sizing = [], [], [], [], {}
    for split in SPLITS:
        with h5py.File(paths[split], "r") as h5:
            t, ep, total, targets, rows = trajectory_labels(h5, task, env)
        time_indices.append(t + row_offset)
        episodes.append(ep + ep_offset)
        pieces.append(targets)
        split_ids.extend([split] * total)
        sizing[split] = dict(rows=rows, episodes=total, transitions=len(t))
        row_offset += rows
        ep_offset += total

    t = np.concatenate(time_indices)
    episode = np.concatenate(episodes)
    split_ids = np.asarray(split_ids)
    folds = outer_and_folds(split_ids)
    for split in SPLITS:
        selected = split_ids == split
        sizing[split]["train_episodes"] = int((selected & (folds >= 0)).sum())
        sizing[split]["test_episodes"] = int((selected & (folds == -1)).sum())
    return dict(t=t, t1=t+1, fold=folds[episode], episode=episode,
                episode_splits=split_ids, episode_folds=folds, sizing=sizing, rows=row_offset,
                targets={name: np.concatenate([p[name] for p in pieces]) for name in pieces[0]})


def embed(models, paths, n_rows, device, batch_size):
    import h5py
    import stable_pretraining as spt
    import torch
    from torchvision.transforms import v2 as T

    stats = spt.data.dataset_stats.ImageNet
    transform = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(**stats), T.Resize(size=224)])
    mean = torch.as_tensor(stats["mean"], device=device).reshape(1, 3, 1, 1)
    std = torch.as_tensor(stats["std"], device=device).reshape(1, 3, 1, 1)
    embeddings = {}
    offset = 0
    total_started = time.monotonic()
    with torch.inference_mode():
        for split in SPLITS:
            with h5py.File(paths[split], "r") as h5:
                pixels = h5["pixels"]
                for at in range(0, len(pixels), batch_size):
                    batch = pixels[at:at + batch_size]
                    image = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float().div_(255)
                    image = (image - mean) / std
                    if offset == 0:
                        torch.testing.assert_close(image[0].cpu(), transform(batch[0]), atol=1e-6, rtol=1e-6)
                    for key, model in models.items():
                        z = model.encode({"pixels": image[:, None]})["emb"][:, 0].cpu().numpy()
                        if z.ndim != 2 or not np.isfinite(z).all():
                            raise ValueError(f"invalid planning embeddings from {key}")
                        if key not in embeddings:
                            embeddings[key] = np.empty((n_rows, z.shape[1]), dtype=np.float32)
                        embeddings[key][offset:offset+len(batch)] = z
                    offset += len(batch)
                    if at == 0 or (at // batch_size) % 100 == 0:
                        print(f"ENCODE {split} {offset}/{n_rows} across {len(models)} models "
                              f"in {time.monotonic()-total_started:.1f}s", flush=True)
    if offset != n_rows:
        raise ValueError("embedding rows and labels differ")
    return embeddings


def probe(task, checkpoint, test_dir, output, device, batch_size):
    from .evaluate import load_checkpoint
    from .protocol import make_environment

    paths = {split: test_dir / f"{split}.h5" for split in SPLITS}
    env = make_environment(task, renderer=False) if task in POSE_BODY else None
    labels = collect_dataset(task, paths, env)
    model = load_checkpoint(checkpoint).to(device).eval().requires_grad_(False)
    model.interpolate_pos_encoding = True
    z = embed({"model": model}, paths, labels["rows"], device, batch_size)["model"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as target:
        json.dump({"task": task, "metrics": fit(z, labels, device),
                   "episode_splits": labels["episode_splits"].tolist(),
                   "episode_folds": labels["episode_folds"].tolist()}, target, allow_nan=False)


def summarize_probes(results, output):
    from itertools import product

    models = {}
    identity = None
    for seed, arm in product(SEEDS, ARMS):
        item = json.loads((results / str(seed) / f"{arm}.json").read_text())
        current = (item["task"], item["episode_splits"], item["episode_folds"])
        if identity is not None and current != identity:
            raise ValueError("Probe results must use the same task and episode partition.")
        identity = current
        models[seed, arm] = item["metrics"]
    _, splits, folds = identity
    folds = np.asarray(folds)
    seed_draw, weights = bootstrap_draws(np.asarray(splits), folds)
    targets = set.intersection(*(set(model) for model in models.values()))
    scored = {}
    for method in ("ridge", "mlp"):
        scored[method] = {}
        for name in sorted(targets):
            drawn = metric_draws(models, name, method, seed_draw, weights, folds)
            scored[method][name] = None if drawn is None else contrasts(*drawn)
    output.write_text(json.dumps(scored, indent=2) + "\n")
