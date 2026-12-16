"""Episode-held-out conditional action variance in expert-standardized units."""

from dataclasses import dataclass
import json

import numpy as np
from scipy.linalg import qr
from scipy.spatial import cKDTree
from scipy.special import ndtr

BLOCK = 5
BOOTSTRAPS = 2000
RNG = 261209
SETTINGS = ((128, 1), (64, 1), (256, 1), (128, 0.5), (128, 2))


@dataclass
class Sample:
    state: np.ndarray
    action: np.ndarray
    groups: np.ndarray
    displacement: np.ndarray | None
    displacement_recomputed: np.ndarray | None
    expected: np.ndarray | None = None
    expert: np.ndarray | None = None


def episode_arrays(columns):
    offsets = columns["ep_offset"].astype(np.int64)
    lengths = columns["ep_len"].astype(np.int64)
    ends = offsets + lengths
    if not np.array_equal(offsets, np.r_[0, ends[:-1]]) or ends[-1] != len(columns["action"]):
        raise ValueError("Non-contiguous episode offsets")
    if np.any(lengths <= BLOCK):
        raise ValueError("Episode shorter than a model transition")
    return offsets, lengths


def block_rows(offsets, lengths):
    count = (lengths - 1) // BLOCK
    starts = np.repeat(offsets, count) + BLOCK * (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count))
    return starts, starts[:, None] + np.arange(BLOCK), np.repeat(np.arange(len(offsets)), count)


def clipped_innovation(commands, sigma):
    a = (-1 - commands) / sigma
    b = (1 - commands) / sigma
    lower, upper = ndtr(a), ndtr(-b)
    interior = ndtr(b) - lower
    a_pdf = np.exp(-a * a / 2) / np.sqrt(2 * np.pi)
    b_pdf = np.exp(-b * b / 2) / np.sqrt(2 * np.pi)
    mean = upper - lower + commands * interior + sigma * (a_pdf - b_pdf)
    second = lower + upper + (commands * commands + sigma * sigma) * interior
    second += 2 * commands * sigma * (a_pdf - b_pdf) + sigma * sigma * (a * a_pdf - b * b_pdf)
    return mean, np.maximum(second - mean * mean, 0)


def displacement_flags(task, source, columns, receipt, offsets, lengths):
    if "obj" not in columns:
        return None, None
    obj = columns["obj"].reshape(len(columns["obj"]), -1)
    distances = obj - np.repeat(obj[offsets], lengths, axis=0)
    if task in ("push", "drawer") and source in ("expert", "excitation", "dart"):
        distances = np.abs(distances).max(axis=1)
    else:
        distances = np.linalg.norm(distances, axis=1)
    vector = np.maximum.reduceat(distances, offsets) > 0.02
    meta = json.loads(receipt["attrs"].get("meta", "[]"))
    if len(meta) != len(offsets) or not all("obj_moved" in e for e in meta):
        return vector, vector
    return np.array([item["obj_moved"] > 0.02 for item in meta]), vector


def block_sample(task, source, columns, receipt, center, scale):
    offsets, lengths = episode_arrays(columns)
    starts, rows, groups = block_rows(offsets, lengths)
    action = ((columns["action"][rows] - center) / scale).reshape(len(starts), -1)
    moved, moved_recomputed = displacement_flags(task, source, columns, receipt, offsets, lengths)
    sample = Sample(columns["state"][starts], action, groups, moved, moved_recomputed)
    if source == "excitation" or source.startswith("dose-"):
        sigma = np.array(json.loads(receipt["attrs"]["args"])["sigma"])
        commands = columns["expert_action"][rows].astype(np.float64)
        mean, variance = clipped_innovation(commands, sigma)
        sample.expected = (variance / scale**2).reshape(action.shape)
        sample.expert = ((mean - center) / scale).reshape(action.shape)
    return sample


def state_features(state):
    state = np.asarray(state, dtype=np.float64)
    if not np.isfinite(state).all():
        raise ValueError("Non-finite state")
    spread = state.std(axis=0)
    kept = np.ptp(state, axis=0) > 1e-10
    state = (state[:, kept] - state[:, kept].mean(axis=0)) / spread[kept]
    _, upper, pivot = qr(state, mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(upper)) > 1e-9 * abs(upper[0, 0])).sum())
    return np.ascontiguousarray(state[:, np.sort(pivot[:rank])])


def predict_local(state, action, train, query, distance, neighbors, k, bandwidth, ridge=1e-3):
    train_idx = train[neighbors[:, :k]]
    delta = state[train_idx] - state[query, None, :]
    radius = np.maximum(distance[:, k - 1, None] * bandwidth, 1e-12)
    weight = np.exp(-0.5 * np.square(distance[:, :k] / radius))
    weight /= weight.sum(axis=1, keepdims=True)
    mean_delta = (weight[:, None, :] @ delta)[:, 0, :]
    centered = delta - mean_delta[:, None, :]
    transpose_weighted = centered.transpose(0, 2, 1) * weight[:, None, :]
    cov = transpose_weighted @ centered
    diag = np.arange(cov.shape[-1])
    cov[:, diag, diag] += ridge
    slopes = np.linalg.solve(cov, mean_delta[..., None])
    coeff = weight - (slopes.transpose(0, 2, 1) @ transpose_weighted)[:, 0, :]
    return (coeff[:, None, :] @ action[train_idx])[:, 0, :]


def exact_neighbors(train, query, k, workers, backend):
    if backend == "tree":
        return cKDTree(train).query(query, k=k, workers=workers)
    distances = np.empty((len(query), k))
    indices = np.empty((len(query), k), dtype=np.intp)
    train_norm = np.einsum("nd,nd->n", train, train)
    roundoff = 32 * train.shape[1] * np.finfo(train.dtype).eps * max(train_norm.max(), 1)
    fallback = None
    for start in range(0, len(query), 256):
        block = query[start:start + 256]
        size = len(block)
        square = block @ train.T
        square *= -2
        square += train_norm[None, :]
        block_norm = np.einsum("nd,nd->n", block, block)
        square += block_norm[:, None]
        near = np.argpartition(square, k, axis=1)[:, :k + 1]
        approximate = np.take_along_axis(square, near, axis=1)
        closest = np.sort(approximate, axis=1)[:, -2:]
        ambiguous = np.diff(closest, axis=1)[:, 0] <= roundoff
        near = np.take_along_axis(near, approximate.argsort(axis=1)[:, :k], axis=1)
        direct = np.linalg.norm(block[:, None, :] - train[near], axis=-1)
        order = direct.argsort(axis=1)
        near = np.take_along_axis(near, order, axis=1)
        direct = np.take_along_axis(direct, order, axis=1)
        if np.any(ambiguous):
            if fallback is None:
                fallback = cKDTree(train)
            direct[ambiguous], near[ambiguous] = fallback.query(block[ambiguous], k=k, workers=workers)
        distances[start:start + size] = direct
        indices[start:start + size] = near
    return distances, indices


def fit(sample, settings, workers, integrate_noise, backend):
    state = state_features(sample.state)
    groups, labels = np.unique(sample.groups, return_inverse=True)
    fold = np.empty(len(groups), dtype=int)
    fold[np.random.default_rng(RNG).permutation(len(groups))] = np.arange(len(groups)) % 5
    labels = fold[labels]
    residuals = {setting: np.empty_like(sample.action) for setting in settings}
    target = sample.expert if integrate_noise and sample.expert is not None else sample.action
    for ix in range(5):
        train, test = np.flatnonzero(labels != ix), np.flatnonzero(labels == ix)
        distance, neighbors = exact_neighbors(state[train], state[test], max(k for k, _ in settings), workers, backend)
        for start in range(0, len(test), 128):
            subset = slice(start, start + 128)
            query = test[subset]
            for k, bandwidth in settings:
                predicted = predict_local(state, target, train, query, distance[subset], neighbors[subset], k, bandwidth)
                residuals[(k, bandwidth)][query] = sample.action[query] - predicted
    return residuals, state.shape[1]


def matrix_summary(matrix, axis):
    trace = np.trace(matrix, axis1=-2, axis2=-1)
    along = (axis @ matrix @ axis)
    return np.stack([trace / len(axis), np.linalg.eigvalsh(matrix)[..., 0], along, (trace - along) / (len(axis) - 1)], axis=-1)


def as_interval(point, distribution):
    lo, hi = np.quantile(distribution, [0.025, 0.975], axis=0)
    return np.stack([point, lo, hi], axis=-1).tolist()


def summarize(sample, residual, axis):
    count = np.bincount(sample.groups)
    valid = count > 0
    count = count[valid]
    n_ep, d = len(count), residual.shape[1]
    per_ep = np.zeros((len(valid), d, d))
    np.add.at(per_ep, sample.groups, residual[:, :, None] * residual[:, None, :])
    per_ep = per_ep[valid]
    distribution = np.empty((BOOTSTRAPS, 4))
    moved_boot = np.empty(BOOTSTRAPS)
    rng = np.random.default_rng(RNG)
    for start in range(0, BOOTSTRAPS, 40):
        size = min(40, BOOTSTRAPS - start)
        picks = rng.integers(n_ep, size=(size, n_ep), dtype=np.int32)
        multiplicity = np.zeros((size, n_ep), dtype=np.float64)
        np.add.at(multiplicity, (np.arange(size)[:, None], picks), 1)
        matrices = (multiplicity @ per_ep.reshape(n_ep, -1)).reshape(-1, d, d)
        matrices /= (multiplicity @ count)[:, None, None]
        distribution[start:start + size] = matrix_summary(matrices, axis)
        if sample.displacement is not None:
            moved_boot[start:start + size] = sample.displacement[picks].mean(axis=1) * 100
    point = matrix_summary(per_ep.sum(axis=0) / count.sum(), axis)
    result = {"intervals": as_interval(point, distribution)}
    if sample.displacement is not None:
        result["displacement"] = as_interval(sample.displacement.mean() * 100, moved_boot)
        result["displacement_count"] = int(sample.displacement.sum())
        result["displacement_recomputed_count"] = int(sample.displacement_recomputed.sum())
    if sample.expected is not None:
        result["clip_expected"] = float(sample.expected.mean())
        result["clip_empirical"] = float(np.square(sample.action - sample.expert).mean())
        result["relative_deviation"] = float((point[0] - result["clip_expected"]) / result["clip_expected"])
        policy_residual = residual - (sample.action - sample.expert)
        result["block_offset_clip_expected"] = sample.expected.reshape(-1, BLOCK, d // BLOCK).mean(axis=(0, 2)).tolist()
        result["block_offset_q"] = np.square(residual).reshape(-1, BLOCK, d // BLOCK).mean(axis=(0, 2)).tolist()
        result["block_offset_policy_mse"] = np.square(policy_residual).reshape(-1, BLOCK, d // BLOCK).mean(axis=(0, 2)).tolist()
    return result, distribution[:, 0]



def load_columns(dataset):
    import h5py

    names = ("ep_offset", "ep_len", "action", "state", "obj", "expert_action")
    with h5py.File(dataset, "r") as file:
        return ({name: file[name][:] for name in names if name in file},
                {"attrs": {key: file.attrs[key] for key in ("meta", "args") if key in file.attrs}})


def conditional_variance(task, source, dataset, expert_dataset, expert_scaler,
                         workers=1, integrate_noise=False, backend="tree"):
    scaler = json.loads(expert_scaler.read_text())
    center, scale = np.asarray(scaler["mean"]), np.asarray(scaler["scale"])
    if np.any(scale <= 0):
        raise ValueError("Expert action scales must be positive.")
    expert, metadata = load_columns(expert_dataset)
    reference = block_sample(task, "expert", expert, metadata, center, scale)
    centered = reference.action - reference.action.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, -1]
    if dataset == expert_dataset:
        sample = reference
    else:
        data, metadata = load_columns(dataset)
        sample = block_sample(task, source, data, metadata, center, scale)
    residuals, features = fit(sample, SETTINGS, workers, integrate_noise, backend)
    return {
        "task": task, "source": source, "state_features": features,
        "episodes": len(np.unique(sample.groups)), "blocks": len(sample.groups),
        "action_dimensions": len(axis),
        "fits": {f"{k}/{bandwidth}": summarize(sample, residual, axis)[0]
                 for (k, bandwidth), residual in residuals.items()},
    }
