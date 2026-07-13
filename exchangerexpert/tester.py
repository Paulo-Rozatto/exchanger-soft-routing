import logging
import random
import time
import types
from pydoc import locate

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter

from .train.test import test
from .utils.checkpoint import load_model_from_checkpoint

logger = logging.getLogger("test")


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    resolved_yaml = OmegaConf.to_yaml(resolved_cfg, sort_keys=False)

    logger.info("Configs:\n" + resolved_yaml)

    assert cfg.mode == "test", \
        f"Testing script can only be executed in 'test' mode. Mode is currently set to {cfg.mode}"

    # Seeding
    seed = cfg.seed if cfg.seed is not None else np.random.randint(0, 2**32 - 1)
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

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        if props.major >= 8:
            torch.set_float32_matmul_precision("high")
            logger.info(
                f"Enabled float32 matmul precision: high (compute capability {props.major}.{props.minor} >= 8.0)"
            )
    else:
        device = torch.device("cpu")

    # Model
    model = hydra.utils.instantiate(cfg.model, recursive=True)
    logger.info(f"Model architecture:\n{model}")

    if not cfg.test.checkpoint:
        raise ValueError("You must provide cfg.test.checkpoint for evaluation.")

    model = load_model_from_checkpoint(
        model, cfg.test.checkpoint, device, logger, strict=cfg.test.strict_loading
    )

    model = model.to(device)
    logger.info(f"Model moved to {device}")

    # Dataset
    test_dataset = hydra.utils.instantiate(cfg.dataset, crop_size=cfg.test.crop_size, temp_drop_rate=0.0, mode="test", logger=logger)

    collate_fn = locate(cfg.dataset.collate_fn)
    assert isinstance(collate_fn, types.FunctionType)

    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=cfg.test.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
        num_workers=cfg.test.num_workers,
    )

    # Criterion + Metrics
    criterion = hydra.utils.instantiate(cfg.loss)
    metrics = hydra.utils.instantiate(cfg.metrics)

    # TensorBoard writer
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir  # type: ignore
    writer = SummaryWriter(log_dir=output_dir)

    logger.info("Starting evaluation...")
    start_time = time.time()

    test_loss, results = test(
        model, test_loader, criterion, device, cfg, logger, metrics, writer, epoch=1
    )

    elapsed = time.time() - start_time
    hours, rem = divmod(elapsed, 3600)
    minutes, seconds = divmod(rem, 60)

    writer.close()

    logger.info("Final Test Metrics:")
    metrics.log_metrics(results, logger, epoch=1, total_epochs=1,
                        loss=test_loss, elapsed_time=elapsed, prefix="Test")

    logger.info("Testing finished.")
    logger.info(
        f"Total testing time: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"
    )


if __name__ == "__main__":
    main()
