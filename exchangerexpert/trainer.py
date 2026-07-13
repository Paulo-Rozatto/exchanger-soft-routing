import logging
import random
import time
import types
from pydoc import locate
from functools import partial

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter

from .train.train import train_epoch
from .train.validate import validate
from .utils.checkpoint import (
    load_model_from_checkpoint,
    resume_from_checkpoint,
    save_checkpoint,
)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    resolved_yaml = OmegaConf.to_yaml(resolved_cfg, sort_keys=False)

    logger = logging.getLogger(f"{cfg.name}_train")

    logger.info("Configs:\n" + resolved_yaml)

    assert cfg.mode == 'train', \
        f"Training script can only be executed in 'train' mode. Mode is currently set to {cfg.mode}"

    seed = cfg.seed if cfg.seed is not None \
        else np.random.randint(0, 2**32 - 1)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if cfg.cudnn.deterministic:
        torch.backends.cudnn.deterministic = True
    if cfg.cudnn.benchmark:
        torch.backends.cudnn.benchmark = True

    logger.info(f"Seed: {seed}")
    logger.info(f"CUDNN deterministic: {torch.backends.cudnn.deterministic}")
    logger.info(f"CUDNN benchmark: {torch.backends.cudnn.benchmark}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        if props.major >= 8:
            torch.set_float32_matmul_precision('high')
            logger.info(
                f"Enabled float32 matmul precision: high (compute capability {props.major}.{props.minor} >= 8.0)")
    else:
        device = torch.device("cpu")

    model = hydra.utils.instantiate(cfg.model, recursive=True)
    logger.info(f"Model architecture:\n{model}")

    # Selective weigth decay
    lr = cfg.optimizer.lr
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        weight_decay = cfg.optimizer.weight_decay
        if key.endswith('.bias') or len(value.shape) == 1:
            weight_decay = 0.
        else:
            weight_decay = cfg.optimizer.weight_decay

        logger.info(f'Params: {key}, LR: {lr}, Weight_Decay: {weight_decay}')
        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    optimizer = hydra.utils.instantiate(
        cfg.optimizer, params=model.parameters())

    total_params = sum(p.numel()
                       for p in model.parameters() if p.requires_grad) / 1000000.
    logger.info(f"Total parameters: {total_params:.2f}M")

    total_params = sum(p.numel()
                       for p in model.parameters() if p.requires_grad)
    total_params_mb = total_params * 4 / (1024 ** 2)  # float32 = 4 bytes
    logger.info(f"Total parameters memory: {total_params_mb:.2f} MB")

    if cfg.train.init_from_checkpoint:
        model = load_model_from_checkpoint(
            model, cfg.train.init_from_checkpoint, device, logger, strict=cfg.train.strict_loading, optimizer=optimizer
        )

    model = model.to(device)
    logger.info(f"Model moved to {device}")

    train_dataset = hydra.utils.instantiate(
        cfg.dataset, mode='train', crop_size=cfg.train.crop_size, logger=logger)
    val_dataset = hydra.utils.instantiate(
        cfg.dataset, mode='val', crop_size=cfg.val.crop_size, logger=logger)

    collate_fn = locate(cfg.dataset.collate_fn)
    assert isinstance(collate_fn, types.FunctionType)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=collate_fn,
        num_workers=cfg.train.num_workers,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        dataset=val_dataset,
        batch_size=cfg.val.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
        num_workers=cfg.val.num_workers,
        pin_memory=True
    )

    steps_per_epoch = len(train_loader)
    max_iters = cfg.train.epochs * steps_per_epoch
    logger.info(f"Max iters (runtime): {max_iters}")

    warmup_iters = int(cfg.scheduler.warmup_iters_ratio * max_iters)
    milestones = [int(s * max_iters) for s in cfg.scheduler.lr_step]

    scheduler = hydra.utils.instantiate(
        cfg.scheduler,
        optimizer=optimizer,
        warmup_iters=warmup_iters,
        milestones=milestones,
        max_iters=max_iters,
    )

    if  isinstance(scheduler, partial):
        scheduler = scheduler()

    criterion = hydra.utils.instantiate(cfg.loss)

    output_dir = hydra.core.hydra_config.HydraConfig.get(
    ).runtime.output_dir  # type: ignore
    writer = SummaryWriter(log_dir=output_dir)

    train_metrics = hydra.utils.instantiate(cfg.metrics)
    val_metrics = hydra.utils.instantiate(cfg.metrics)

    start_epoch = 1
    global_step = 0
    best_epoch = 0
    best_val_loss = 1e9
    best_miou = -1
    best_results = None
    start_time = time.time()

    if cfg.train.resume_from_checkpoint:
        model, optimizer, scheduler, start_epoch, global_step, best_val_loss = \
            resume_from_checkpoint(
                model, optimizer, scheduler, cfg.train.resume_from_checkpoint, device, logger
            )

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        logger.info(f"Starting epoch {epoch}/{cfg.train.epochs}")

        global_step, _ = train_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, cfg, logger, train_metrics, writer, global_step, epoch
        )

        val_loss, results = validate(
            model, val_loader, criterion, device, cfg, logger, val_metrics, writer, epoch)

        if results['mIoU'] > best_miou:
            best_epoch = epoch
            best_val_loss = val_loss
            best_miou = results['mIoU']
            best_results = results
            logger.info(f"New best mIoU: {best_miou:.4f}")

        torch_rng_state = torch.get_rng_state()
        numpy_rng_state = np.random.get_state()
        python_rng_state = random.getstate()
        cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None

        train_metrics.reset()
        val_metrics.reset()

        save_checkpoint(
            model, optimizer, scheduler, epoch, global_step,
            best_val_loss, resolved_cfg, seed, logger,
            torch_rng_state, numpy_rng_state, python_rng_state, cuda_rng_state,
            output_dir=output_dir,
            is_best=(results['mIoU'] == best_miou),
            task=cfg.name
        )

    total_time = time.time() - start_time

    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)

    writer.close()
    logger.info("Best metrics:")
    val_metrics.log_metrics(best_results, logger, best_epoch,
                            cfg.train.epochs, best_val_loss, prefix="Best val")

    logger.info("Training finished.")
    logger.info(
        f"Total training time: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}")

    # best_ckpt_path = f"{output_dir}/best_model.pth"
    # logger.info(f"Loading best model from {best_ckpt_path}")
    # model = load_model_from_checkpoint(
    #     model, best_ckpt_path, device, logger, strict=True
    # )

    # PASTIS_PALETTE = [
    #     (0, 0, 0),         # 0 - No data / background
    #     (255, 0, 0),       # 2 - Beet
    #     (255, 127, 0),     # 3 - Potato
    #     (255, 212, 0),     # 4 - Wheat
    #     (191, 255, 0),     # 5 - Barley
    #     (85, 255, 0),      # 6 - Corn
    #     (0, 255, 170),     # 7 - Sunflower
    #     (0, 234, 255),     # 8 - Soybean
    #     (0, 85, 255),      # 9 - Sorghum
    #     (127, 0, 255),     # 10 - Tomato
    #     (255, 0, 170),     # 11 - Leguminous fodder
    #     (255, 85, 127),    # 12 - Other fodder
    #     (170, 170, 170),   # 13 - Rapeseed
    #     (85, 170, 127),    # 14 - Orchard
    #     (170, 85, 255),    # 15 - Vineyard
    #     (0, 170, 127),     # 16 - Protein crops
    #     (85, 85, 85),      # 17 - Hemp
    #     (170, 255, 127),   # 18 - Vegetables
    #     (0, 127, 85),      # 19 - Floral crops
    #     (127, 127, 0),     # 20 - Mixed crops
    #     (255, 255, 255),   # 1 - Other
    # ]

    # log_inference_samples(model, val_loader, device, writer, num_classes=cfg.dataset.num_classes,
    #                       tag="Best val", max_samples=4, palette=PASTIS_PALETTE[:cfg.dataset.num_classes])


if __name__ == "__main__":
    main()
