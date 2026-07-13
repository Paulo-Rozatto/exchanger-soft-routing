import torch
from pathlib import Path
from collections import OrderedDict

skip = [
    # "group_token_pe_nwd",
    # "group_token_nwd",
    # "update_mixer_patch",
    # "update_mixer_channel_layers"
]


def load_model_from_checkpoint(model, checkpoint_path, device, logger, strict=True, optimizer=None):
    """
    Load model weights from a checkpoint with detailed logging, including size and optimizer info.
    Skips weights with mismatching shapes instead of throwing errors.
    """
    logger.info(f"Loading model weights from checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Accept either state_dict or full checkpoint
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))

    # Strip "module." prefix
    filtered_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace("module.", "") if k.startswith("module.") else k
        filtered_state_dict[name] = v

    model_state = model.state_dict()

    unexpected_keys = []
    skipped_keys_shape = []

    final_state_dict = OrderedDict()

    logger.info(f"Keys in checkpoint: {len(filtered_state_dict)}")
    logger.info(f"Keys in model: {len(model_state)}")

    # Validate key + shape
    for key, ckpt_tensor in filtered_state_dict.items():

        if key not in model_state:
            unexpected_keys.append(key)
            continue

        model_tensor = model_state[key]

        if ckpt_tensor.shape != model_tensor.shape or any([skip_key in key for skip_key in skip]):
            skipped_keys_shape.append((key, ckpt_tensor.shape, model_tensor.shape))
            continue  # skip mismatching shapes

        # Shape matches → keep it
        final_state_dict[key] = ckpt_tensor

    # Log unexpected/mismatched keys
    if unexpected_keys:
        logger.warning(f"Unexpected keys not found in model: {len(unexpected_keys)}")
        for i, k in enumerate(unexpected_keys, 1):
            logger.warning(f"  {i}. {k}")

    if skipped_keys_shape:
        logger.warning(f"Skipped keys with mismatching shape: {len(skipped_keys_shape)}")
        for i, (k, ckpt_shape, model_shape) in enumerate(skipped_keys_shape, 1):
            logger.warning(f"  {i}. {k}: ckpt{ckpt_shape} vs model{model_shape}")

    # Compute loading stats
    loaded_params = sum(v.numel() for v in final_state_dict.values())
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters loaded: {loaded_params}/{total_params} "
                f"({loaded_params/total_params*100:.2f}%)")

    # Load partial weights
    model.load_state_dict(final_state_dict, strict=False)

    return model


def resume_from_checkpoint(model, optimizer, scheduler, checkpoint_path, device, logger):
    """
    Resume training from a checkpoint.

    Args:
        model: Model instance
        optimizer: Optimizer instance
        scheduler: Scheduler instance
        checkpoint_path: Path to the checkpoint file
        device: Target device
        logger: Logger instance

    Returns:
        model, optimizer, scheduler, start_epoch, global_step, best_val_loss
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise RuntimeError(
            f"Checkpoint path '{checkpoint_path}' does not exist.")

    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    if 'torch_rng_state' in checkpoint:
        torch.set_rng_state(checkpoint['torch_rng_state'])
    if 'numpy_rng_state' in checkpoint:
        import numpy as np
        np.random.set_state(checkpoint['numpy_rng_state'])
    if 'python_rng_state' in checkpoint:
        import random
        random.setstate(checkpoint['python_rng_state'])
    if 'cuda_rng_state' in checkpoint and torch.cuda.is_available():
        torch.cuda.set_rng_state(checkpoint['cuda_rng_state'])

    start_epoch = checkpoint['epoch'] + 1
    global_step = checkpoint['global_step']
    best_val_loss = checkpoint['best_val_loss']

    logger.info(
        f"Resumed from epoch {checkpoint['epoch']}, global step {global_step}, "
        f"best validation accuracy {best_val_loss:.2f}%"
    )

    return model, optimizer, scheduler, start_epoch, global_step, best_val_loss


def save_checkpoint(model, optimizer, scheduler, epoch, global_step,
                    best_val_loss, resolved_cfg, seed, logger,
                    torch_rng_state, numpy_rng_state, python_rng_state, cuda_rng_state=None,
                    is_best=False, output_dir=".", task =""):
    """
    Save training checkpoint (only keep last, best and final).

    Args:
        model: Model instance
        optimizer: Optimizer instance
        scheduler: Scheduler instance
        epoch: Current epoch
        global_step: Global step counter
        best_val_loss: Best validation loss so far
        resolved_cfg: Resolved configuration dictionary
        seed: Random seed
        logger: Logger instance
        torch_rng_state: RNG state of torch
        numpy_rng_state: RNG state of numpy
        python_rng_state: RNG state of random
        cuda_rng_state: RNG state of CUDA (if available)
        is_best: If True, also saves 'best_model.pth'
        is_final: If True, saves 'final_model.pth'
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'global_step': global_step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_loss': best_val_loss,
        'config': resolved_cfg,
        'seed': seed,
        'torch_rng_state': torch_rng_state,
        'numpy_rng_state': numpy_rng_state,
        'python_rng_state': python_rng_state,
    }

    if cuda_rng_state is not None:
        checkpoint['cuda_rng_state'] = cuda_rng_state

    last_path = output_dir / f"{task}_last_checkpoint.pth"
    torch.save(checkpoint, last_path)
    logger.info(f"Last checkpoint saved to {last_path}")

    if is_best:
        best_model_path = output_dir / f"{task}_best_model.pth"
        torch.save(checkpoint, best_model_path)
        logger.info(f"Best model saved to {best_model_path}")
