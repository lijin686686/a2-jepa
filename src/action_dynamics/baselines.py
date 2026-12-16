"""Data preparation, training and CEM for PLDM and DreamerV3."""

import json
import math
import time

import numpy as np
import torch
from torch import nn

from .baseline_models import BLOCK, RES, build
from .protocol import ACTION_DIMS


def frame_transform():
    from torchvision.transforms import v2 as T

    return T.Compose([T.ToImage(), T.Resize(size=RES, antialias=True), T.ToDtype(torch.float32, scale=True)])


def convert(dataset, output):
    import h5py
    import hdf5plugin  # noqa: F401
    from torchvision.transforms import v2 as T

    output.mkdir(parents=True, exist_ok=False)
    resize = T.Resize(size=RES, antialias=True)
    with h5py.File(dataset, "r") as source:
        pixels = source["pixels"]
        target = np.lib.format.open_memmap(output / "pixels.npy", mode="w+", dtype=np.uint8,
                                          shape=(len(pixels), 3, RES, RES))
        for start in range(0, len(pixels), 2000):
            stop = min(start + 2000, len(pixels))
            image = torch.from_numpy(np.ascontiguousarray(pixels[start:stop])).permute(0, 3, 1, 2)
            target[start:stop] = resize(image).numpy()
        target.flush()
        np.savez(output / "episodes.npz",
                 **{name: source[name][:] for name in ("action", "ep_offset", "ep_len")})


class SequenceData:
    def __init__(self, dataset, scaler, length, device):
        self.pixels = torch.from_numpy(np.load(dataset / "pixels.npy", mmap_mode="c")).to(device)
        scale = json.loads(scaler.read_text())
        self.mean, self.scale = (np.asarray(scale[key], np.float32) for key in ("mean", "scale"))
        with np.load(dataset / "episodes.npz", allow_pickle=False) as data:
            action = data["action"].astype(np.float32)
            self.offsets = data["ep_offset"].astype(np.int64)
            starts = data["ep_len"].astype(np.int64) - length * BLOCK
        if np.any(starts <= 0):
            raise ValueError("Episodes must be longer than the training window.")
        self.ends = np.concatenate([[0], np.cumsum(starts)])
        self.actions = torch.from_numpy((action - self.mean) / self.scale).to(device)
        self.length, self.device = length, device
        self.pixel_mean = self.pixels[::97].float().mean((0, 2, 3)) / 255.0
        self.pixel_std = (self.pixels[::97].float() / 255.0).std((0, 2, 3))

    def sample(self, count, generator):
        picks = torch.randint(0, self.ends[-1], (count,), generator=generator).numpy()
        episodes = np.searchsorted(self.ends, picks, side="right") - 1
        starts = torch.as_tensor(self.offsets[episodes] + picks - self.ends[episodes], device=self.device)
        frames = starts[:, None] + torch.arange(self.length + 1, device=self.device)[None] * BLOCK
        actions = starts[:, None] + torch.arange(self.length * BLOCK, device=self.device)[None]
        return self.pixels[frames].float() / 255.0, self.actions[actions].reshape(count, self.length, -1)


def train_baseline(name, task, dataset, scaler, output, seed, steps=None, idm=None, device="cuda"):
    steps = (30000 if name == "pldm" else 20000) if steps is None else steps
    if steps < 1 or (idm is not None and name != "pldm"):
        raise ValueError("Use positive steps and apply the IDM weight only to PLDM.")
    torch.manual_seed(seed)
    np.random.seed(seed)
    output.mkdir(parents=True, exist_ok=False)
    generator = torch.Generator().manual_seed(seed)
    model = build(name, ACTION_DIMS[task], device).to(device)
    if idm is not None:
        model.HP = dict(model.HP, idm_coeff=idm)
    hp = model.HP
    data = SequenceData(dataset, scaler, hp["n_steps"], device)
    if name == "pldm":
        model.pmean.copy_(data.pixel_mean)
        model.pstd.copy_(data.pixel_std)
        base_lr = hp["base_lr"] * hp["batch"] / 256
        optimizer = torch.optim.Adam(model.parameters(), lr=base_lr)
        warmup = int(0.1 * steps)

        def learning_rate(step):
            if step < warmup:
                return base_lr * step / warmup
            decay = 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))
            return base_lr * decay + base_lr * 1e-3 * (1 - decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"], eps=hp["eps"])

        def learning_rate(step):
            return hp["lr"]

    model.train()
    started = time.monotonic()
    with (output / "loss.jsonl").open("x", buffering=1) as log:
        for step in range(steps):
            lr = learning_rate(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, action = data.sample(hp["batch"], generator)
            loss, detail = model.loss(x, action)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at step {step}.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), hp.get("clip", 1e9))
            optimizer.step()
            if step % 200 == 0 or step == steps - 1:
                log.write(json.dumps(dict(step=step, loss=loss.item(), gradient_norm=norm.item(), lr=lr,
                                          seconds=time.monotonic() - started, **detail))+"\n")
            if step + 1 in (steps // 2, steps):
                tag = "final" if step + 1 == steps else "half"
                torch.save(dict(model=name, adim=ACTION_DIMS[task], task=task, seed=seed, step=step + 1,
                                hp=hp, state=model.state_dict(),
                                scaler=dict(mean=data.mean.tolist(), scale=data.scale.tolist())),
                           output / f"ckpt_{tag}.pt")


class PlanningCost(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.dtype_probe = nn.Parameter(torch.zeros(1), requires_grad=False)

    def get_cost(self, info, candidates):
        start = info["pixels"][:, 0, -1].float().to(candidates.device)
        goal = info["goal"][:, 0, -1].float().to(candidates.device)
        return self.model.plan_cost(start, goal, candidates.float())


def evaluate_baseline(task, checkpoint, scaler, pairs, test, output, device="cuda", batch=None, first=None):
    from .evaluate import evaluate_model

    packet = torch.load(checkpoint, map_location=device, weights_only=True)
    if packet["adim"] != ACTION_DIMS[task]:
        raise ValueError("Checkpoint action dimension differs from the task.")
    model = build(packet["model"], packet["adim"], device).to(device)
    model.load_state_dict(packet["state"], strict=True)
    model = PlanningCost(model).to(device).eval().requires_grad_(False)
    evaluate_model(task, model, frame_transform(), scaler, scaler, pairs, test, output,
                   device=device, batch=batch, first=first, baseline=True)
