"""Episode mixtures and DART-style expert-command relabeling."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .collect import COLUMNS, write_index


def mix(output, ranges, relabel=False):
    import h5py

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lengths, segments = [], []
    for path, start, stop in ranges:
        with h5py.File(path, "r") as source:
            if not 0 <= start < stop <= len(source["ep_len"]):
                raise ValueError(f"Invalid episode range: {path} {start} {stop}")
            length = source["ep_len"][start:stop]
            first = int(source["ep_offset"][start])
            lengths.append(length)
            segments.append((Path(path).resolve(), start, stop, first, first + int(length.sum())))
    lengths = np.concatenate(lengths)
    total = int(lengths.sum())
    with TemporaryDirectory(prefix="mixture-", dir=output.parent) as staging:
        temporary = Path(staging) / "mixture.h5"
        with h5py.File(temporary, "w") as dest, h5py.File(segments[0][0], "r") as first:
            for key in COLUMNS:
                dest.create_dataset(key, (total, *first[key].shape[1:]), dtype=first[key].dtype)
            layout = None
            if "pixels" in first:
                px = first["pixels"]
                layout = h5py.VirtualLayout((total, *px.shape[1:]), px.dtype)
            write_index(dest, lengths)
            offset = 0
            metadata = []
            for path, start, stop, low, high in segments:
                with h5py.File(path, "r") as source:
                    end = offset + high - low
                    for key in COLUMNS:
                        dest[key][offset:end] = source[key][low:high]
                    if relabel:
                        dest["action"][offset:end] = np.clip(source["expert_action"][low:high], -1, 1)
                    if layout is not None:
                        frames = h5py.VirtualSource(str(path), "pixels", shape=source["pixels"].shape)
                        layout[offset:end] = frames[low:high]
                    metadata.extend(json.loads(source.attrs["meta"])[start:stop])
                    offset = end
            if layout is not None:
                dest.create_virtual_dataset("pixels", layout)
            dest.attrs["meta"] = json.dumps(metadata)
        temporary.rename(output)
