"""Fit a fresh predictor on frozen, checkpoint-specific representations."""

import h5py
import hdf5plugin  # noqa: F401
import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
import torch
from torch.utils.data import DataLoader

import json
import shutil

from .evaluate import load_checkpoint, normalize_targets
from .train import image_preprocessor


def latent_cache(model, path, dataset, device, row_cap=None):
    tf = image_preprocessor()
    tmp = path.with_suffix(".tmp")
    with h5py.File(dataset, "r") as h, torch.no_grad():
        px = h["pixels"]
        n = min(len(px), row_cap) if row_cap else len(px)
        result = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32",
                                         shape=(n, model.projector.net[-1].out_features))
        for start in range(0, n, 128):
            stop = min(n, start + 128)
            x = torch.from_numpy(px[start:stop]).permute(0, 3, 1, 2).to(device)
            image = tf({"pixels": x})["pixels"].as_subclass(torch.Tensor)
            enc = model.encoder(image, interpolate_pos_encoding=True).last_hidden_state[:, 0]
            result[start:stop] = model.projector(enc).float().cpu().numpy()
        result.flush()
        del result
    tmp.replace(path)
    return np.load(path, mmap_mode="r")


def cached_inputs(dataset, cache, device):
    with h5py.File(dataset, "r") as f:
        lengths, offsets = f["ep_len"][:], f["ep_offset"][:]
        action = torch.from_numpy(f["action"][:])
    valid = action[~torch.isnan(action).any(dim=1)]
    aa = torch.nan_to_num((action - valid.mean(0)) / valid.std(0), 0.0).float()
    starts = np.concatenate([row + np.arange(n - 20 + 1) for row, n in zip(offsets, lengths) if n >= 20])
    starts = starts[starts + 19 < len(cache)]
    return torch.tensor(starts, device=device, dtype=torch.long), aa.to(device), torch.tensor(np.array(cache), device=device)


def fit(source, dataset, seed, output, smoke=False):
    config = json.loads(source.with_name("config.json").read_text())
    device = "cpu" if smoke else "cuda"
    model = load_checkpoint(source).to(device).eval().requires_grad_(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_name("config.json").exists():
        raise FileExistsError(output)
    cache = latent_cache(model, output.with_suffix(".latents.npy"), dataset, device, 130 if smoke else None)
    starts, action, z = cached_inputs(dataset, cache, device)
    pl.seed_everything(seed, workers=True)
    for name in ("action_encoder", "predictor", "pred_proj"):
        setattr(model, name, hydra.utils.instantiate(normalize_targets(config[name])))
    model.encoder.requires_grad_(False)
    model.projector.requires_grad_(False)

    generator = torch.Generator().manual_seed(seed)
    train, val = spt.data.random_split(torch.arange(len(starts)), lengths=[0.9, 0.1], generator=generator)
    opts = dict(batch_size=8 if smoke else 128, num_workers=0, pin_memory=not smoke)
    def collate(items):
        return {"idx": torch.stack(items)}

    loaders = (DataLoader(train, **opts, shuffle=True, drop_last=True, generator=generator, collate_fn=collate),
               DataLoader(val, **opts, shuffle=False, drop_last=False, collate_fn=collate))

    def forward(module, batch, stage):
        idx = batch["idx"]
        module.model.encoder.eval()
        module.model.projector.eval()
        ix = starts[idx, None]
        emb = z[ix + torch.arange(0, 20, 5, device=idx.device)]
        act = action[ix + torch.arange(20, device=idx.device)].reshape(len(ix), 4, -1)
        forecast = module.model.predict(emb[:, :3], module.model.action_encoder(act[:, :3]))
        loss = (forecast - emb[:, 1:]).square().mean()
        module.log(f"{stage}/pred_loss", loss.detach(), on_step=True)
        return {"loss": loss}

    optim = {"model_opt": {"modules": "model", "optimizer": {"type": "AdamW", "lr": 5e-5, "weight_decay": 1e-3},
                           "scheduler": {"type": "LinearWarmupCosineAnnealingLR"}, "interval": "epoch"}}
    module = spt.Module(model=model, forward=forward, optim=optim)
    trainer_opts = dict(accelerator="gpu", devices="auto", max_epochs=20, precision="bf16",
                        gradient_clip_val=1.0, logger=False, enable_checkpointing=False,
                        default_root_dir=str(output.parent))
    if smoke:
        trainer_opts.update(accelerator="cpu", devices=1, precision="32-true", max_epochs=1, limit_train_batches=2, limit_val_batches=1)
    pl.Trainer(**trainer_opts).fit(module, train_dataloaders=loaders[0], val_dataloaders=loaders[1])
    model = module.model.cpu().eval()
    config = source.with_name("config.json")
    json.loads(config.read_text())
    with output.with_name("config.json").open("xb") as target, config.open("rb") as origin:
        shutil.copyfileobj(origin, target)
    torch.save(model.state_dict(), output)
