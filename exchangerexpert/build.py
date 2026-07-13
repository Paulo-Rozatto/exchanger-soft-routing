import os
import random
import logging
import numpy as np
import torch

from omegaconf import OmegaConf, DictConfig
import hydra
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


def _setup_seed_and_backend(cfg: DictConfig):
    seed = cfg.seed if cfg.seed is not None else np.random.randint(0, 2**32 - 1)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if cfg.cudnn.deterministic:
        torch.backends.cudnn.deterministic = True
    if cfg.cudnn.benchmark:
        torch.backends.cudnn.benchmark = True

    return seed


def _setup_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        if props.major >= 8:
            torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")
    return device


def load_cfg(config_dir="../configs", config_name="config", overrides=None):
    """
    Load Hydra config without launching a Hydra job.
    """
    overrides = overrides or []

    config_dir = os.path.abspath(config_dir)    

    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides)

    return cfg


def build_model_from_cfg(cfg: DictConfig, setup_env=True):
    """
    Instantiate model (and optionally environment) from a DictConfig.
    """
    logger = logging.getLogger("builder")

    if setup_env:
        seed = _setup_seed_and_backend(cfg)
        device = _setup_device()

        logger.info(f"Seed: {seed}")
        logger.info(f"Device: {device}")
        logger.info(f"CUDNN deterministic: {torch.backends.cudnn.deterministic}")
        logger.info(f"CUDNN benchmark: {torch.backends.cudnn.benchmark}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = instantiate(cfg.model, recursive=True)
    model.to(device)

    return model, device


def build_model(config_dir="../configs", config_name="config", overrides=None):
    """
    One-liner for notebooks.
    """
    cfg = load_cfg(config_dir, config_name, overrides)
    return build_model_from_cfg(cfg)
