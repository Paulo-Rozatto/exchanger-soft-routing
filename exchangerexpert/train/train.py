import time
import torch

def train_epoch(model, dataloader, optimizer, scheduler, criterion, device, cfg, logger, metrics, writer, global_step, epoch):
    model.train()
    running_loss = 0.0
    steps_per_epoch = len(dataloader)

    max_mem = 0
    start_time = time.time()
    batch_start = start_time

    for step, batch in enumerate(dataloader, 1):
        data_time = time.time() - batch_start

        data, temporal_data, temporal_mask, pad_mask, labels, field_ids = batch

        data = data.to(device)
        temporal_data = temporal_data.to(device)
        temporal_mask = temporal_mask.to(device)
        pad_mask = pad_mask.to(device)
        labels = labels.long().to(device)

        outputs = model(data, temporal_data, temporal_mask, pad_mask)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        preds = torch.argmax(outputs, dim=1)
        metrics.update(preds, labels)

        if torch.cuda.is_available():
            max_mem = torch.cuda.max_memory_allocated() // (1024 * 1024)

        batch_time = time.time() - batch_start
        running_loss += loss.detach().item()

        if step % cfg.log.interval == 0 or step == 1 or step == steps_per_epoch:
            eta_seconds = batch_time * (steps_per_epoch - step)
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))

            logger.info(
                f"[Train] Epoch {epoch}/{cfg.train.epochs} "
                f"[{step}/{steps_per_epoch}] "
                f"eta: {eta_str} "
                f"lr: {optimizer.param_groups[0]['lr']:.8f} "
                f"loss: {loss.item():.4f} ({running_loss/step:.4f}) "
                f"time: {batch_time:.3f}s "
                f"data: {data_time:.3f}s "
                f"max mem: {max_mem}MB"
            )

        global_step += 1
        batch_start = time.time()

    epoch_loss = running_loss / steps_per_epoch
    results = metrics.get_metrics()
    elapsed = time.time() - start_time
    metrics.log_metrics(results, logger, epoch, cfg.train.epochs,
                        epoch_loss, elapsed, writer, f"train", cfg.name)

    return global_step, results
