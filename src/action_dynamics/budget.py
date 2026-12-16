"""Episode prefixes and the fixed-update training loader."""

import json
from pathlib import Path

import numpy as np
import torch


def restrict_episodes(dataset, episodes, scaler_path):
    np.testing.assert_array_equal(dataset.lengths, np.full(3000, 100))
    np.testing.assert_array_equal(dataset.offsets, np.arange(3000) * 100)
    if dataset.span != 20 or episodes not in (750, 1500):
        raise ValueError("Episode prefixes require 750 or 1500 episodes and a 20-frame clip.")
    dataset.clip_indices = dataset.clip_indices[:episodes * 81]
    dataset.lengths = dataset.lengths[:episodes]
    dataset.offsets = dataset.offsets[:episodes]
    actions = dataset._cache["action"][:episodes * 100].copy()
    dataset._cache["action"] = actions
    tensor = torch.from_numpy(actions)
    tensor = tensor[~torch.isnan(tensor).any(dim=1)]
    mean, scale = tensor.mean(0), tensor.std(0)
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid prefix action statistics.")
    Path(scaler_path).write_text(json.dumps({
        "mean": mean.tolist(), "scale": scale.tolist(), "n": len(tensor),
        "episodes": episodes, "ddof": 1,
    }) + "\n")


class FixedStepSampler(torch.utils.data.Sampler):
    def __init__(self, size, batch_size, updates, generator):
        self.size = size
        self.generator = generator
        self.complete = size // batch_size * batch_size
        self.total = updates * batch_size
        if not self.complete or self.total % self.complete:
            raise ValueError("The update budget must contain a whole number of complete passes.")

    def __len__(self):
        return self.total

    def __iter__(self):
        for _ in range(self.total // self.complete):
            order = torch.randperm(self.size, generator=self.generator)
            yield from order[:self.complete].tolist()
