import torch


class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int = None, device: str = 'cpu'):
        """
        Args:
            num_classes (int): Number of segmentation classes
            ignore_index (int, optional): Label to ignore in metrics (e.g. 255 in Pascal VOC). Defaults to None.
        """
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = torch.device(device)
        self.reset()

    def reset(self):
        """Reset confusion matrix"""
        self.confusion_matrix = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.int64
        ).to(self.device)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Update confusion matrix with predictions and targets.

        Args:
            preds (Tensor): Predictions of shape (N, H, W) or (H, W)
            targets (Tensor): Ground truth of shape (N, H, W) or (H, W)
        """
        preds = preds.view(-1).to(torch.int64).to(self.device)
        targets = targets.view(-1).to(torch.int64).to(self.device)

        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            preds = preds[mask]
            targets = targets[mask]

        k = (targets >= 0) & (targets < self.num_classes)
        indices = self.num_classes * targets[k] + preds[k]
        cm = torch.bincount(indices, minlength=self.num_classes**2)
        cm = cm.reshape(self.num_classes, self.num_classes)
        self.confusion_matrix += cm

    def get_metrics(self):
        """Compute IoU per class, mean IoU, accuracy per class, and overall accuracy."""
        cm = self.confusion_matrix.float()

        # True Positives, False Positives, False Negatives
        tp = cm.diag()
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp
        denom = tp + fp + fn

        # IoU per class
        iou_per_class = tp / denom.clamp(min=1)
        miou = iou_per_class.mean()

        # Accuracy per class
        acc_per_class = tp / cm.sum(dim=1).clamp(min=1)
        overall_acc = tp.sum() / cm.sum().clamp(min=1)

        results = {
            "iou_per_class": iou_per_class.tolist(),
            "mIoU": miou.item(),
            "accuracy_per_class": acc_per_class.tolist(),
            "overall_accuracy": overall_acc.item(),
        }

        return results

    def log_metrics(self, results, logger, epoch, total_epochs, loss=None, elapsed_time=None, writer=None, prefix="train", task: str = ""):

        msg = f"[{prefix}] Epoch {epoch}/{total_epochs} "
        msg += f"- loss: {loss:.4f} " if loss is not None else ""
        msg += f"- mIoU: {results['mIoU']:.4f} " \
            f"- acc: {results['overall_accuracy']:.4f} "
        msg += f"- time: {elapsed_time:.1f}s" if elapsed_time is not None else ""

        logger.info(msg)

        logger.info(
            f"[{prefix}] IoU: {[round(v, 4) for v in results['iou_per_class']]}"
        )
        logger.info(
            f"[{prefix}] Acc: {[round(v, 4) for v in results['accuracy_per_class']]}\n"
        )

        if writer is not None and epoch is not None:
            task = task.strip()
            if task != "" and not task.endswith("/"):
                task += "/"

            writer.add_scalar(f"{task}{prefix}/loss", loss, epoch)
            writer.add_scalar(f"{task}{prefix}/mIoU", results["mIoU"], epoch)
            writer.add_scalar(f"{task}{prefix}/overall_acc",
                              results["overall_accuracy"], epoch)

            if task != "":
                task = task[:-1] + "_"

            for cls_id, (iou, acc) in enumerate(zip(results["iou_per_class"], results["accuracy_per_class"])):
                writer.add_scalar(
                    f"{task}per_class/{prefix}/class_{cls_id}_iou", iou, epoch)
                writer.add_scalar(
                    f"{task}per_class/{prefix}/class_{cls_id}_acc", acc, epoch)

        return results
