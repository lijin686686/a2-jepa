"""Population action statistics for planning. Training uses its own normalization."""

import json
from pathlib import Path

import numpy as np


def fit(actions):
    actions = np.asarray(actions).astype(np.float64)
    scale = actions.std(0).tolist()
    return {"mean": actions.mean(0).tolist(), "scale": scale, "std": scale, "n": len(actions)}


def write_scaler(dataset, output):
    import h5py

    with h5py.File(dataset, "r") as source:
        values = fit(source["action"][:])
    Path(output).write_text(json.dumps(values) + "\n")


def load_scaler(path):
    from sklearn.preprocessing import StandardScaler

    ref = json.loads(Path(path).read_text())
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(ref["mean"])
    scaler.scale_ = np.asarray(ref["scale"])
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler
