"""Paired table summaries for configured experiment contrasts."""

import csv
import json
from pathlib import Path
import random

import numpy as np

from .protocol import SPLITS
from .statistics import TABLE_SPLITS, paired_bootstrap, read_results


def load_comparison(directory, task, seeds, arms, count):
    counts = {split: count for split in SPLITS} if isinstance(count, int) else count
    panels = {split: np.empty((len(seeds), counts[split], len(arms)), dtype=np.int8)
              for split in SPLITS}
    identities = {}
    for arm_index, (label, location) in enumerate(arms.items()):
        name = location.get("arm", label)
        cohort = directory / location.get("directory", ".")
        for seed_index, seed in enumerate(seeds):
            for split in SPLITS:
                path = cohort / task / str(seed) / name / f"{split}.jsonl"
                ids, outcome = read_results(path, counts[split])
                if ids != identities.setdefault(split, ids):
                    raise ValueError(f"Evaluation pairs differ in {path}.")
                panels[split][seed_index, :, arm_index] = outcome
    return tuple(panels.values())


def joint_draw_order(values, rng):
    seeds, splits, pairs, _ = values.shape
    seed_indices = rng.integers(seeds, size=(2000, seeds, 1, 1))
    pair_indices = rng.integers(pairs, size=(2000, seeds, splits, pairs))
    samples = values[seed_indices, np.arange(splits)[None, None, :, None], pair_indices]
    point = values.mean(axis=(0, 2)) * 100
    draws = samples.mean(axis=(1, 3)).transpose(1, 0, 2) * 100
    return (np.concatenate((point, point[1:].mean(axis=0, keepdims=True))),
            np.concatenate((draws, draws[1:].mean(axis=0, keepdims=True))))


def pooled_shift_draw_order(values, seed, interleaved=False):
    seeds, _, arms = values[0].shape
    panels = (*values, np.concatenate(values[1:], axis=1))
    points, draws = [], []
    for panel in panels:
        rng = np.random.default_rng(seed)
        count = panel.shape[1]
        points.append(100 * panel.mean(axis=(0, 1)))
        if interleaved:
            resampled = np.empty((2000, arms))
            for i in range(len(resampled)):
                picked = rng.integers(seeds, size=(seeds, 1))
                pairs_picked = rng.integers(count, size=(seeds, count))
                resampled[i] = panel[picked, pairs_picked].mean(axis=(0, 1))
            draws.append(100 * resampled)
        else:
            seed_draws = rng.integers(seeds, size=(2000, seeds, 1))
            pair_draws = rng.integers(count, size=(2000, seeds, count))
            draws.append(100 * panel[seed_draws, pair_draws].mean(axis=(1, 2)))
    return np.stack(points), np.stack(draws)


def ordered_pooled_draws(values, rng):
    seeds = values[0].shape[0]
    panels = (*values, np.concatenate(values[1:], axis=1))
    points, draws = [None] * 4, [None] * 4
    for index in (3, 0, 1, 2):
        panel = panels[index]
        n_pairs = panel.shape[1]
        seed_draw = rng.integers(seeds, size=(2000, seeds, 1))
        pair_draw = rng.integers(n_pairs, size=(2000, seeds, n_pairs))
        points[index] = panel.mean(axis=(0, 1)) * 100
        draws[index] = panel[seed_draw, pair_draw].mean(axis=(1, 2)) * 100
    return np.stack(points), np.stack(draws)


def choices_draw_order(values, seed):
    """Resample paired outcomes with Python's choices stream."""
    n_seeds, n_pairs, n_arms = values[0].shape
    points, draws = [], []
    groups = [(panel,) for panel in values]
    groups.append(values[1:])
    for panels in groups:
        rng = random.Random(seed)
        totals = np.empty((2000, n_arms), dtype=np.int64)
        for i in range(len(totals)):
            picked = rng.choices(range(n_seeds), k=n_seeds)
            totals[i] = sum(
                panel[index, rng.choices(range(n_pairs), k=n_pairs)].sum(axis=0)
                for index in picked for panel in panels
            )
        count = len(panels) * n_seeds * n_pairs
        points.append(100 * (sum(panel.sum(axis=(0, 1)) for panel in panels) / count))
        draws.append(100 * (totals / count))
    return np.stack(points), np.stack(draws)


def calculate_metric(values, arms, weights):
    if "divide" in weights:
        numerator, denominator = weights["divide"]
        with np.errstate(divide="ignore", invalid="ignore"):
            return calculate_metric(values, arms, numerator) / calculate_metric(values, arms, denominator)
    if not weights.keys() <= arms.keys():
        raise ValueError(f"Unknown arms in contrast: {weights.keys() - arms.keys()}")
    coefficients = np.array([weights.get(arm, 0) for arm in arms])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return values @ coefficients


def comparison_rows(spec, directory, rng):
    arms = spec["inputs"]
    seeds = spec.get("seeds", [3072, 3073, 3074])
    metrics = spec.get("metrics", {arm: {arm: 1} for arm in arms})
    panels = {}
    for task in spec["tasks"]:
        task_seeds = spec.get("task_seeds", {}).get(task, seeds)
        values = load_comparison(directory, task, task_seeds, arms, spec.get("pairs", 300))
        method = spec.get("task_bootstrap", {}).get(task, {})
        order = method.get("draw_order", spec.get("draw_order"))
        seed = method.get("bootstrap_seed", spec.get("bootstrap_seed", 0))
        task_rng = np.random.default_rng(seed) if method else rng
        if order == "joint":
            point, draws = joint_draw_order(np.stack(values, axis=1), task_rng)
        elif order == "python-choices":
            point, draws = choices_draw_order(values, seed)
        elif order in ("pooled-shift", "pooled-shift-interleaved"):
            point, draws = pooled_shift_draw_order(
                values, seed, interleaved=order == "pooled-shift-interleaved"
            )
        elif order == "ordered-pooled":
            for _ in range(method.get("preceding_contrasts", 0)):
                ordered_pooled_draws(values, task_rng)
            point, draws = ordered_pooled_draws(values, task_rng)
        else:
            generator = task_rng if order == "continuous" else None
            point, draws = paired_bootstrap(np.stack(values, axis=1), seed=seed, rng=generator)
        panels[task] = point, draws, len(task_seeds)
    if spec.get("equal_task_mean"):
        points, draws, _ = zip(*panels.values(), strict=True)
        panels["mean"] = np.mean(points, axis=0), np.mean(draws, axis=0), ""
    for task, (points, draws, count) in panels.items():
        for index, split in enumerate(TABLE_SPLITS):
            if split not in spec.get("splits", TABLE_SPLITS):
                continue
            for name, weights in metrics.items():
                estimate = calculate_metric(points[index], arms, weights)
                distribution = calculate_metric(draws[index], arms, weights)
                valid = distribution[np.isfinite(distribution)]
                low, high = np.quantile(valid, [0.025, 0.975]) if len(valid) else ("", "")
                yield dict(task=task, split=split, metric=name, seeds=count,
                           estimate=estimate if np.isfinite(estimate) else "", low=low, high=high)


def summarize_comparison(config, directory, output):
    spec = json.loads(Path(config).read_text())
    rng = np.random.default_rng(spec.get("bootstrap_seed", 0))
    directory = Path(directory)
    settings = spec.get("schedule_directories")
    if settings is None:
        rows = list(comparison_rows(spec, directory, rng))
    else:
        rows = [dict(schedule=schedule, **row) for schedule, folder in settings.items()
                for row in comparison_rows(spec, directory / folder, rng)]
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
