import torch
import time


def validate(model, dataloader, criterion, device, cfg, logger, metrics, writer, epoch):
    with torch.no_grad():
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

            outputs = model(data, temporal_data, temporal_mask, pad_mask)
            loss = criterion(outputs, labels)

            running_loss += loss.detach().item()

            preds = torch.argmax(outputs, dim=1)

            metrics.update(preds, labels)

            batch_time = time.time() - batch_start
            if step % cfg.log.interval == 0 or step == 1 or step == steps:
                eta_seconds = batch_time * (steps - step)
                eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))

                logger.info(
                    f"[Val] Epoch {epoch}/{cfg.train.epochs} "
                    f"[{step}/{steps}] "
                    f"eta: {eta_str} "
                    f"loss: {loss.item():.4f} ({running_loss/step:.4f}) "
                    f"time: {batch_time:.3f}s"
                )

            batch_start = time.time()

        epoch_loss = running_loss / steps
        results = metrics.get_metrics()
        elapsed = time.time() - start_time
        metrics.log_metrics(results, logger, epoch, cfg.train.epochs,
                            epoch_loss, elapsed, writer, f"val", cfg.name)

        return epoch_loss, results
