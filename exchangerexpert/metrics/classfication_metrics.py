import torch


class ClassificationMetrics:
    def __init__(self, num_classes: int, ignore_index: int = None, device: str = 'cpu'):
        """
        Args:
            num_classes (int): Number of classes
            ignore_index (int, optional): Label to ignore in metrics (e.g., -1). Defaults to None.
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
            preds (Tensor): Predictions of shape (N,) (class indices)
            targets (Tensor): Ground truth of shape (N,)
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
        """
        Compute metrics:
            - Precision per class
            - Recall per class
            - F1 score per class
            - IoU per class
            - Mean Precision, Recall, F1, IoU
            - Overall Accuracy (OA)
        """
        cm = self.confusion_matrix.float()

        # True Positives, False Positives, False Negatives
        tp = cm.diag()
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp
        denom_iou = tp + fp + fn

        # Metrics per class
        precision = tp / (tp + fp).clamp(min=1)
        recall = tp / (tp + fn).clamp(min=1)
        f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
        iou_per_class = tp / denom_iou.clamp(min=1)

        # Averages
        mean_precision = precision.mean()
        mean_recall = recall.mean()
        mean_f1 = f1.mean()
        miou = iou_per_class.mean()

        # Overall Accuracy
        overall_acc = tp.sum() / cm.sum().clamp(min=1)

        return {
            "precision_per_class": precision.tolist(),
            "recall_per_class": recall.tolist(),
            "f1_per_class": f1.tolist(),
            "iou_per_class": iou_per_class.tolist(),
            "mean_precision": mean_precision.item(),
            "mean_recall": mean_recall.item(),
            "mean_f1": mean_f1.item(),
            "mIoU": miou.item(),
            "overall_accuracy": overall_acc.item(),
        }

    def log_metrics(self, results, logger, epoch, total_epochs, loss=None, elapsed_time=None, writer=None, prefix="train", task=""):
        """
        Log metrics to console/logger and optionally to TensorBoard.

        Args:
            results (dict): Metrics dictionary from get_metrics()
            logger: Logger instance
            epoch (int, optional): Current epoch
            total_epochs (int, optional): Total number of epochs
            loss (float, optional): Training/validation loss
            elapsed_time (float, optional): Time elapsed for the epoch
            writer (SummaryWriter, optional): TensorBoard writer
            prefix (str): "train" or "val"
        """
        msg = f"[{prefix}]"
        msg += f" Epoch {epoch}/{total_epochs}"
        msg += f" - loss: {loss:.4f}" if loss is not None else ""
        msg += f" - Precision: {results['mean_precision']:.4f}" \
               f" - Recall: {results['mean_recall']:.4f}" \
               f" - F1: {results['mean_f1']:.4f}" \
               f" - mIoU: {results['mIoU']:.4f}" \
               f" - acc: {results['overall_accuracy']:.4f}"

        if elapsed_time is not None:
            msg += f" - time: {elapsed_time:.1f}s"

        logger.info(msg)

        # Per-class metrics
        logger.info(
            f"[{prefix}] Prec: {[round(v, 4) for v in results['precision_per_class']]}")
        logger.info(
            f"[{prefix}] Rec:  {[round(v, 4) for v in results['recall_per_class']]}")
        logger.info(
            f"[{prefix}] F1:   {[round(v, 4) for v in results['f1_per_class']]}")
        logger.info(
            f"[{prefix}] IoU:  {[round(v, 4) for v in results['iou_per_class']]}\n")

        # TensorBoard logging
        if writer is not None and epoch is not None:
            task = task.strip()
            if task != "" and not task.endswith("/"):
                task += "/"

            writer.add_scalar(f"{task}{prefix}/loss", loss, epoch)

            # TODO: that part can be placed inside for-loop as well
            writer.add_scalar(f"{task}{prefix}/mean_precision",
                              results["mean_precision"], epoch)
            writer.add_scalar(f"{prefix}/mean_recall",
                              results["mean_recall"], epoch)
            writer.add_scalar(f"{task}{prefix}/mean_f1",
                              results["mean_f1"], epoch)
            writer.add_scalar(f"{task}{prefix}/mIoU", results["mIoU"], epoch)
            writer.add_scalar(f"{task}{prefix}/overall_acc",
                              results["overall_accuracy"], epoch)

            if task != "":
                task = task[:-1] + "_"

            for cls_id, (prec, rec, f1, iou) in enumerate(
                zip(results["precision_per_class"],
                    results["recall_per_class"],
                    results["f1_per_class"],
                    results["iou_per_class"])
            ):
                writer.add_scalar(
                    f"{task}per_class/{prefix}/class_{cls_id}_precision", prec, epoch)
                writer.add_scalar(
                    f"{task}per_class/{prefix}/class_{cls_id}_recall", rec, epoch)
                writer.add_scalar(
                    f"{task}per_class/{prefix}/class_{cls_id}_f1", f1, epoch)
                writer.add_scalar(
                    f"{task}per_class/{prefix}/class_{cls_id}_iou", iou, epoch)

        return results
