"""Paired resampling over training seeds and frozen evaluation pairs."""

import csv
import json
from pathlib import Path

import numpy as np

from .protocol import ARMS, SPLITS, TASKS, TRAINING_SEEDS

TABLE_SPLITS = (*SPLITS, "shifted")
METRICS = {
    **dict(zip(ARMS, np.eye(4))),
    "idm-on-expert": [-1, 1, 0, 0],
    "idm-on-excitation": [0, 0, -1, 1],
    "joint-minus-expert": [-1, 0, 0, 1],
    "interaction": [1, -1, -1, 1],
}


def paired_bootstrap(values, draws=2000, seed=0, *, rng=None):
    """Return split-level point estimates and draws for seed x split x pair x arm inputs."""
    if values.ndim != 4 or values.shape[1] != 3:
        raise ValueError("Expected seed x three splits x pair x arm input.")
    n_seeds, _, n_pairs, _ = values.shape
    if rng is None:
        rng = np.random.default_rng(seed)
    points = 100 * values.mean(axis=(0, 2))
    seeded = rng.integers(n_seeds, size=(draws, n_seeds, 1))
    resampled = []
    for i in range(3):
        pairs = rng.integers(n_pairs, size=(draws, n_seeds, n_pairs))
        resampled.append(100 * values[seeded, i, pairs, :].mean(axis=(1, 2)))
    resampled = np.stack(resampled)
    return (
        np.concatenate([points, points[1:].mean(axis=0, keepdims=True)]),
        np.concatenate([resampled, resampled[1:].mean(axis=0, keepdims=True)]),
    )


def read_results(path, count):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if len(rows) != count or any(type(row["success"]) is not bool for row in rows):
        raise ValueError(f"Expected {count} Boolean outcomes in {path}.")
    identities = [(row["k"], row["ep"], row["t"]) for row in rows]
    if len(set(identities)) != count or [row[0] for row in identities] != list(range(count)):
        raise ValueError(f"Unexpected pair order or identity in {path}.")
    return identities, [int(row["success"]) for row in rows]


def load_panel(directory, task, seeds, arms, splits, count=300):
    directory = Path(directory)
    values = np.empty((len(seeds), len(splits), count, len(arms)), dtype=np.int8)
    expected = {}
    for i, seed in enumerate(seeds):
        for j, split in enumerate(splits):
            for k, arm in enumerate(arms):
                path = directory / task / str(seed) / arm / f"{split}.jsonl"
                identities, results = read_results(path, count)
                if identities != expected.setdefault(split, identities):
                    raise ValueError(f"Evaluation pairs differ in {path}.")
                values[i, j, :, k] = results
    return values


def rows_for(panel, task, n_seeds):
    points, draws = panel
    for i, split in enumerate(TABLE_SPLITS):
        for key, coefficient in METRICS.items():
            low, high = np.quantile(draws[i] @ coefficient, [0.025, 0.975])
            yield dict(task=task, split=split, metric=key, seeds=n_seeds,
                       estimate=float(points[i] @ coefficient), low=float(low), high=float(high))


def summarize(directory, output, tasks=TASKS, seeds=TRAINING_SEEDS, count=300, seed=0):
    # One generator threaded through the tasks: each task gets its own resampling indices.
    # Training seeds are independent across tasks, so the task-mean row must not reuse
    # the same seed and pair indices for every task.
    rng = np.random.default_rng(seed)
    panels = {task: paired_bootstrap(load_panel(directory, task, seeds, ARMS, SPLITS, count), rng=rng)
              for task in tasks}
    mean = tuple(np.stack([panel[i] for panel in panels.values()]).mean(axis=0) for i in range(2))
    rows = [row for task, panel in [*panels.items(), ("mean", mean)] for row in rows_for(panel, task, len(seeds))]
    for task in tasks:
        if not (Path(directory) / task / str(seeds[0]) / "random").exists():
            continue
        percentages = {}
        for split in SPLITS:
            data = load_panel(directory, task, seeds, ("random",), (split,), count)
            successes, observations = int(data.sum()), data.size
            rate = successes / observations
            z = 1.959963984540054
            denominator = 1 + z * z / observations
            center = (rate + z * z / (2 * observations)) / denominator
            spread = z * np.sqrt(rate * (1 - rate) / observations + z * z / (4 * observations ** 2)) / denominator
            percentages[split] = 100 * rate
            rows.append(dict(task=task, split=split, metric="random", seeds=len(seeds),
                             estimate=100*rate, low=100*(center-spread), high=100*(center+spread)))
        rows.append(dict(task=task, split="shifted", metric="random", seeds=len(seeds),
                         estimate=np.mean([percentages[split] for split in SPLITS[1:]]), low="", high=""))
    for split in TABLE_SPLITS:
        random_values = [row["estimate"] for row in rows if row["metric"] == "random" and row["split"] == split]
        if len(random_values) == len(tasks):
            rows.append(dict(task="mean", split=split, metric="random", seeds=len(seeds),
                             estimate=np.mean(random_values), low="", high=""))
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
