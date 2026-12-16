"""Dose readouts and paired summaries for two-arm planner comparisons."""

import csv
from pathlib import Path

import numpy as np

from .protocol import SPLITS
from .statistics import load_panel


def excitation_dose(dataset):
    import h5py

    with h5py.File(dataset, "r") as source:
        executed = source["action"][:].astype(np.float64)
        expert = source["expert_action"][:].astype(np.float64)
    difference = (executed - expert) ** 2
    return {"per_action_coordinate": difference.mean(axis=0).tolist(),
            "mean": float(difference.mean()), "rows": len(difference)}


def optimizer_comparison(directory, output, seeds=(3072, 3073, 3074)):
    directory = Path(directory)
    rng = np.random.default_rng(5959)
    seed_draws = rng.integers(len(seeds), size=(2000, len(seeds)))
    pair_draws = rng.integers(100, size=(2, 2000, len(seeds), 100))
    rows = []
    for task in ("push", "drawer"):
        for method in ("cem", "icem", "mppi", "gbp", "hybrid"):
            values = load_panel(directory / method, task, seeds,
                                ("expert", "excitation"), SPLITS[1:], count=100)
            expert, excited = values.transpose(3, 1, 0, 2)
            outcomes = np.stack((expert, excited, excited - expert))
            sampled = outcomes[:, np.arange(2)[:, None, None, None],
                               seed_draws[None, :, :, None], pair_draws]
            resampled = sampled.mean(axis=(3, 4)) * 100
            point = outcomes.mean(axis=(2, 3)) * 100
            for split, draws, points in zip(
                (*SPLITS[1:], "shifted"),
                (*resampled.transpose(1, 0, 2), resampled.mean(axis=1)),
                (*point.T, point.mean(axis=1)),
                strict=True,
            ):
                for measure, center, replications in zip(
                    ("expert", "excitation", "difference"), points, draws, strict=True
                ):
                    low, high = np.percentile(replications, [2.5, 97.5])
                    rows.append(dict(task=task, optimizer=method, split=split, measure=measure,
                                     estimate=center, low=low, high=high, seeds=len(seeds)))
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
