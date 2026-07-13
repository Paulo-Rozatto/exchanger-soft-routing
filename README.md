# Exchanger Soft Routing

This repository contains the official implementation of the paper **"Soft Routing-Inspired Specialization for Efficient Satellite Image Time Series Segmentation"** accepted at the International Conference on Computational Science and Its Applications (ICCSA) 2026.

**[Paper Link (Springer)](https://link.springer.com/chapter/10.1007/978-3-032-30488-9_3)**

![](figs/architecture.png)

---

## Overview

Satellite image time series (SITS) segmentation requires models capable of capturing complex temporal patterns while maintaining computational efficiency. Motivated by Mixture-of-Experts (MoE) principles, we introduce a soft routing-inspired specialization to the Exchanger architecture. Our configurations achieve baseline-level accuracy on the PASTIS and MTLCC benchmarks while reducing FLOPs by up to 30%, lowering latency, and increasing throughput.

| Model | mIoU (PASTIS) | mIoU (MTLCC) | Params | GFLOPs |
| --- | --- | --- | --- | --- |
| Exchanger+Unet | 66.8% | 90.7% | 8.08 M | 300 |
| Exchanger+Mask2Former | 67.9% | 90.5% | 24.59 M | 329 |
| Exchanger+Unet (our training) | 68.67% | 91.07% | 8.08 M | 300 |
| Ours (16, 8)+Unet | **68.81%**<br> | **91.62%**<br> | 9.93 M | 276|
| Ours (4, 2)+Unet | 68.78% | 91.40% | 8.34 M | **210**<br> |

(GFLOPs are computed using a dummy input of size 30 × 10 × 128 × 128)


## Repository Structure

The project is structured using Hydra for configuration management and PyTorch for the deep learning models.

* `configs/`: Hydra configuration files for datasets, losses, metrics, models, optimizers, and training tasks.
* `exchangerexpert/`: The main Python package containing the model architectures, data loaders, training scripts, and utilities.
* `notebooks/`: Jupyter notebooks for data visualization and exploration.
* `README.md`: Project documentation.
* `requirements.txt` & `setup.py`: Dependency management and package installation.

---

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/Paulo-Rozatto/exchanger-soft-routing.git
cd exchanger-soft-routing

# Install dependencies
pip install -r requirements.txt

```

---

## Running Experiments

Our training protocol consists of two stages: pretraining the temporal encoder on a classification task, followed by fine-tuning the full spatiotemporal model on the main semantic segmentation (semseg) task.

### 1. Pretraining (Classification)

Run the classification task to pretrain the temporal encoder. Replace `$run_name` and `$fold` with your desired experiment name and cross-validation fold number.

```bash
python -m exchangerexpert.trainer \
    run_name=$run_name \
    task=classification \
    fold=$fold \
    model.temporal_encoder.num_token_list=[16,16] \
    model.temporal_encoder.num_expert_list=[8,8] \
    hydra.run.dir=outputs/$run_name/fold_$fold

```

### 2. Main Task (Semantic Segmentation)

After pretraining, initialize the segmentation model using the checkpoint from the previous step and train on the main task.

```bash
python -m exchangerexpert.trainer \
    run_name=$run_name \
    task=semseg \
    fold=$fold \
    train.batch_size=8 \
    train.epochs=20 \
    model.temporal_encoder.num_token_list=[16,16] \
    model.temporal_encoder.num_expert_list=[8,8] \
    hydra.run.dir=outputs/$run_name/fold_$fold \
    train.init_from_checkpoint=outputs/$run_name/fold_$fold/classification_best_model.pth

```

---

## Citation

If you find this code or our paper useful in your research, please consider citing:

```bibtex
@inproceedings{de2026soft,
  title={Soft Routing-Inspired Specialization for Efficient Satellite Image Time Series Segmentation},
  author={de Magalh{\~a}es Rozatto, Paulo Victor and Villela, Saulo Moraes and da Silva Maciel, Luiz Maur{\'\i}lio and Vieira, Marcelo Bernardes},
  booktitle={International Conference on Computational Science and Its Applications},
  pages={38--51},
  year={2026},
  organization={Springer}
}

```

---

## Acknowledgments

We would like to express our gratitude to Cai-X and the creators of the base Exchanger architecture. This repository is built upon the foundational work provided in their original implementation. For more details on the baseline model, please visit their repository at [https://github.com/TotalVariation/Exchanger4SITS](https://github.com/TotalVariation/Exchanger4SITS).