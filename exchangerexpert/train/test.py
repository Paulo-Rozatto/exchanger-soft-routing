import torch
import time


@torch.no_grad()
def test(model, dataloader, criterion, device, cfg, logger, metrics, writer, epoch):
    model.eval()
    running_loss = 0.0
    steps = len(dataloader)

    start_time = time.time()
    batch_start = start_time

    for step, batch in enumerate(dataloader, 1):
        data, temporal_data, temporal_mask, pad_mask, labels, field_ids = batch

        data = data.to(device)
        temporal_data = temporal_data.to(device)
        temporal_mask = temporal_mask.to(device)
        pad_mask = pad_mask.to(device)
        labels = labels.long().to(device)

        # Forward
        outputs = model(data, temporal_data, temporal_mask, pad_mask)
        loss = criterion(outputs, labels)

        running_loss += loss.item()

        # Predictions
        preds = torch.argmax(outputs, dim=1)
        metrics.update(preds, labels)

        # Logging
        batch_time = time.time() - batch_start
        if step % cfg.log.interval == 0 or step == 1 or step == steps:
            eta_seconds = batch_time * (steps - step)
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))

            logger.info(
                f"[Test] Epoch {epoch}/{cfg.train.epochs} "
                f"[{step}/{steps}] "
                f"eta: {eta_str} "
                f"loss: {loss.item():.4f} ({running_loss/step:.4f}) "
                f"time: {batch_time:.3f}s"
            )

        batch_start = time.time()

    # Epoch summary
    epoch_loss = running_loss / steps
    results = metrics.get_metrics()
    elapsed = time.time() - start_time

    metrics.log_metrics(
        results, logger, epoch, cfg.train.epochs,
        epoch_loss, elapsed, writer, "Test"
    )

    return epoch_loss, results
