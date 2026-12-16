"""Train the LeWM predictor and optional inverse dynamics head."""

from functools import partial
from pathlib import Path

import torch

from .idm import inverse_loss, make_head


def forward(module, batch, stage, history, sigreg_weight, idm_weight, preprocessor, idm_blocks=1,
            auxiliary="standard", fork_objective=None):
    target_pixels = None
    if auxiliary == "pixel-reconstruction":
        from .auxiliary import reconstruction_target

        target_pixels = reconstruction_target(batch["pixels"])
    if batch["pixels"].dtype == torch.uint8:
        batch["pixels"] = preprocessor({"pixels": batch["pixels"]})["pixels"].as_subclass(torch.Tensor)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = module.model.encode(batch)
    embeddings = output["emb"]
    context = embeddings[:, :history]
    prediction = module.model.predict(context, output["act_emb"][:, :history])
    target = embeddings[:, 1:]
    output["pred_loss"] = (prediction - target).pow(2).mean()
    output["sigreg_loss"] = module.sigreg(embeddings.transpose(0, 1))
    output["loss"] = output["pred_loss"] + sigreg_weight * output["sigreg_loss"]
    if auxiliary == "centered-sigreg":
        centered = embeddings - embeddings.mean(dim=1, keepdim=True)
        output["sigreg_loss"] = module.sigreg(centered.transpose(0, 1))
        output["loss"] = output["pred_loss"] + sigreg_weight * output["sigreg_loss"]
    if idm_weight:
        output["inv_loss"] = inverse_loss(module.model.aux_inv, embeddings, batch["action"], idm_blocks)
        output["loss"] = output["loss"] + idm_weight * output["inv_loss"]
    if fork_objective is not None:
        fork_objective(module.model, output, embeddings, output["act_emb"], preprocessor)
    module.log_dict(
        {f"{stage}/{key}": value.detach() for key, value in output.items() if key.endswith("loss")},
        on_step=True, sync_dist=True,
    )
    if target_pixels is not None:
        reconstruction = module.model.aux_pixel(embeddings.flatten(0, 1))
        recon_loss = (reconstruction.float() - target_pixels).square().mean()
        module.log(f"{stage}/reconstruction_loss", recon_loss.detach(), on_step=True)
        output["loss"] = output["loss"] + recon_loss
    return output


class ZScoreNormalizer:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, value):
        return ((value - self.mean) / self.std).float()


def normalizer(dataset):
    import numpy as np
    from stable_pretraining import data

    raw = torch.from_numpy(np.array(dataset.get_col_data("action")))
    raw = raw[~torch.isnan(raw).any(dim=1)]
    transform = ZScoreNormalizer(raw.mean(0, keepdim=True).clone(), raw.std(0, keepdim=True).clone())
    return data.transforms.WrapTorchTransform(transform, source="action", target="action")


def image_preprocessor():
    from stable_pretraining import data

    target = dict(source="pixels", target="pixels")
    return data.transforms.Compose(
        data.transforms.ToImage(**data.dataset_stats.ImageNet, **target),
        data.transforms.Resize(224, **target),
    )


def train(dataset_path, output, seed, idm_weight, workers, epochs=20, sigreg_weight=0.09,
          pixel_device="accelerator", device="gpu", batch_size=128, limit_batches=None, init_seed=None,
          idm_blocks=1, episode_prefix=None, updates_per_epoch=None, auxiliary="standard",
          forks=None, fork_weight=None):
    import hdf5plugin  # noqa: F401
    import hydra
    import lightning as pl
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from omegaconf import OmegaConf

    from .lewm.module import SIGReg

    dataset_path = Path(dataset_path).resolve(strict=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    spt.set(cache_dir=str(output / "logs"))
    dataset = swm.data.load_dataset(
        str(dataset_path), cache_dir=str(output), transform=None, num_steps=4, frameskip=5,
        keys_to_load=["pixels", "action"], keys_to_cache=["action"],
    )
    if episode_prefix is not None:
        from .budget import restrict_episodes

        if updates_per_epoch is None:
            raise ValueError("The episode prefix requires an update budget.")
        restrict_episodes(dataset, episode_prefix, output / "planning_scaler.json")
    image = image_preprocessor()
    transforms = [] if pixel_device == "accelerator" else [image]
    transforms.append(normalizer(dataset))
    dataset.transform = spt.data.transforms.Compose(*transforms)

    generator = torch.Generator().manual_seed(seed)
    split_data = dataset
    fork_objective = None
    if forks is not None:
        import numpy as np
        from .forking import ForkObjective

        if episode_prefix is not None or idm_weight or fork_weight is None:
            raise ValueError("The fixed-budget forking arm uses forward training without IDM.")
        with np.load(Path(forks) / "branches.npz", allow_pickle=False) as branch_file:
            keep = int(branch_file["episodes"])
        indices = np.flatnonzero(np.asarray(dataset.clip_indices)[:, 0] < keep)
        split_data = torch.utils.data.Subset(dataset, indices.tolist())
        fork_objective = ForkObjective(Path(forks), fork_weight)
    train_set, validation_set = spt.data.random_split(
        split_data, lengths=[0.9, 1 - 0.9], generator=generator
    )
    loader_options = dict(batch_size=batch_size, num_workers=workers, pin_memory=True)
    if workers:
        loader_options.update(persistent_workers=True, prefetch_factor=2)
    order = {"shuffle": True}
    if episode_prefix is not None:
        from .budget import FixedStepSampler

        order = {"sampler": FixedStepSampler(len(train_set), batch_size, updates_per_epoch, generator)}
    train_loader = torch.utils.data.DataLoader(
        train_set, **loader_options, **order, drop_last=True, generator=generator
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_set, **loader_options, shuffle=False, drop_last=False
    )
    model_config = OmegaConf.load(Path(__file__).with_name("model.yaml"))
    config = OmegaConf.create({"history_size": 3, "img_size": 224, "embed_dim": 192})
    config.model = model_config
    config.model.action_encoder.input_dim = 5 * dataset.get_dim("action")
    if auxiliary == "film":
        config.model.predictor._target_ = "action_dynamics.auxiliary.FiLMPredictor"
    # The training seed controls the data order. Initialization uses a separate optional seed.
    with torch.random.fork_rng(devices=[], enabled=init_seed is not None):
        if init_seed is not None:
            torch.random.default_generator.manual_seed(init_seed)
        model = hydra.utils.instantiate(config.model)
        if idm_weight:
            model.aux_inv = make_head(config.embed_dim, config.model.action_encoder.input_dim, idm_blocks)
        if auxiliary == "pixel-reconstruction":
            from .auxiliary import pixel_decoder

            model.aux_pixel = pixel_decoder(config.embed_dim)
        if fork_objective is not None:
            from .forking import lookback_head

            model.aux_look = lookback_head(config.embed_dim)

    objective = partial(
        forward, history=config.history_size, sigreg_weight=sigreg_weight,
        idm_weight=idm_weight, preprocessor=image, idm_blocks=idm_blocks, auxiliary=auxiliary,
        fork_objective=fork_objective,
    )
    scheduler = {"type": "LinearWarmupCosineAnnealingLR"}
    if epochs == 1 and limit_batches == 1:
        scheduler.update(warmup_steps=0, max_steps=1)
    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": {"type": "AdamW", "lr": 5e-5, "weight_decay": 1e-3},
            "scheduler": scheduler,
            "interval": "epoch",
        },
    }
    data = spt.data.DataModule(train=train_loader, val=validation_loader)
    learning = spt.Module(
        model=model, sigreg=SIGReg(knots=17, num_proj=1024), forward=objective, optim=optimizers
    )

    class SaveFinalWeights(pl.Callback):
        def on_train_epoch_end(self, trainer, module):
            if not trainer.is_global_zero or trainer.current_epoch + 1 != epochs:
                return
            resolved = OmegaConf.to_container(config.model, resolve=True)
            from json import dumps

            (output / "config.json").write_text(dumps(resolved, indent=2) + "\n")
            weights = {name: tensor for name, tensor in module.model.state_dict().items()
                       if not name.startswith(("aux_inv.", "aux_pixel.", "aux_look."))}
            torch.save(weights, output / f"weights_epoch_{epochs}.pt")

    extra = {} if limit_batches is None else dict(
        limit_train_batches=limit_batches, limit_val_batches=limit_batches
    )
    if updates_per_epoch is not None and episode_prefix is None:
        extra["limit_train_batches"] = updates_per_epoch
    trainer = pl.Trainer(
        accelerator=device, devices="auto", max_epochs=epochs, precision="bf16",
        gradient_clip_val=1.0, num_sanity_val_steps=1, logger=False,
        default_root_dir=str(output), callbacks=[SaveFinalWeights()], **extra,
    )
    spt.Manager(trainer=trainer, module=learning, data=data)()
