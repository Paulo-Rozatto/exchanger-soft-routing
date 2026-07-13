import logging
import random
import time

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from fvcore.nn import FlopCountAnalysis


def measure_latency(model, dummy_input, device, warmup=10, iters=50):
    model.eval()

    with torch.no_grad():
        # Warm-up
        for _ in range(warmup):
            _ = model(*dummy_input)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.time()

        for _ in range(iters):
            _ = model(*dummy_input)

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.time()

    avg_time = (end - start) / iters
    return avg_time


def run_benchmark_T(model, device, B, C, H, W, T):
    x = torch.randn(B, T, C, H, W, dtype=torch.float32).to(device)
    dates = (torch.rand(B, T) * 100).long().to(device)
    temporal_mask = torch.zeros(B, T).bool().to(device)
    padding_mask = torch.zeros(B, T, H, W).bool().to(device)

    dummy_input = (x, dates, temporal_mask, padding_mask)

    with torch.no_grad():
        _ = model(*dummy_input)

    flops = FlopCountAnalysis(model, dummy_input)
    gflops = flops.total() / 1e9

    avg_time = measure_latency(model, dummy_input, device)

    fps = B / avg_time
    frame_fps = (B * T) / avg_time

    # cleanup happens automatically when function exits
    return gflops, avg_time, fps, frame_fps


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    resolved_yaml = OmegaConf.to_yaml(resolved_cfg, sort_keys=False)

    logger = logging.getLogger(f"{cfg.name}_train")
    logger.info("Configs:\n" + resolved_yaml)

    # -----------------------
    # Reproducibility
    # -----------------------
    seed = cfg.seed if cfg.seed is not None else np.random.randint(
        0, 2**32 - 1)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Seed: {seed}")
    logger.info(f"Device: {device}")

    # -----------------------
    # Model
    # -----------------------
    model = hydra.utils.instantiate(cfg.model, recursive=True)
    model = model.to(device)
    model.eval()

    logger.info(f"Model architecture:\n{model}")

    total_params = sum(p.numel()
                       for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params/1e6:.2f}M")
    logger.info(f"Total parameters memory: {total_params*4/(1024**2):.2f} MB")

    # -----------------------
    # Benchmark settings
    # -----------------------
    B, C, H, W = 1, 10, 128, 128
    T_values = [10, 20, 30, 40]

    results = []

    # -----------------------
    # Loop over T
    # -----------------------
    for T in T_values:
        logger.info(f"\n===== Running benchmark for T={T} =====")

        gflops, avg_time, fps, frame_fps = run_benchmark_T(
            model, device, B, C, H, W, T
        )

        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        logger.info(f"T={T}")
        logger.info(f"  GFLOPs: {gflops:.2f}")
        logger.info(f"  Latency: {avg_time*1000:.2f} ms")
        logger.info(f"  FPS (samples): {fps:.2f}")
        logger.info(f"  FPS (frames): {frame_fps:.2f}")

        results.append({
            "T": T,
            "gflops": gflops,
            "latency_ms": avg_time * 1000,
            "fps": fps,
            "frame_fps": frame_fps,
        })

    # -----------------------
    # Final summary
    # -----------------------
    logger.info("\n========== FINAL RESULTS ==========")
    for r in results:
        logger.info(
            f"T={r['T']:2d} | "
            f"{r['gflops']:.2f} GFLOPs | "
            f"{r['latency_ms']:.2f} ms | "
            f"{r['fps']:.2f} samples/s | "
            f"{r['frame_fps']:.2f} frames/s"
        )


if __name__ == "__main__":
    main()
