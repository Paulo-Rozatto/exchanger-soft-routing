import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from typing import Literal, Optional, Tuple
import pandas as pd

# Remapping used by MTLCC
remap_label_dict = {
    0: 17, 1: 0, 2: 1, 3: 2, 5: 3, 8: 4, 9: 5, 12: 6, 13: 7, 15: 8,
    16: 9, 17: 10, 19: 11, 22: 12, 23: 13, 24: 14, 25: 15, 26: 16
}

class MTLCC(Dataset):
    def __init__(
        self,
        path: str,
        mode: Literal['train', 'val', 'test'],
        crop_size: int,
        z_norm: bool,
        ignore_index: int,
        temp_drop_rate: Optional[Tuple[float, float]],
        logger=None,
        **kwargs
    ):
        super(MTLCC, self).__init__()

        assert mode in ['train', 'val', 'test'], \
            f"Mode {mode} invalid. Must be one of ['train','val','test']"

        assert 24 % crop_size == 0, \
            "Crop size must divide 128 (MTLCC patches are 24x24)."

        if temp_drop_rate is not None:
            assert len(temp_drop_rate) == 2
            assert 0 <= temp_drop_rate[0] < 1
            assert 0 <= temp_drop_rate[1] < 1

        logger = logger.info if logger is not None else print
        logger(f"Loading MTLCC {mode} split")

        self.path = path
        self.mode = mode
        self.crop_size = crop_size
        self.grid_size = 24 // crop_size
        self.total_crops = self.grid_size * self.grid_size

        self.z_norm = z_norm
        self.ignore_index = ignore_index
        self.temp_drop_rate = temp_drop_rate
        self.void_label = 17
        self.max_val = 65535

        # Paths CSV contains pickle paths
        mode_name = "eval" if mode == "val" else mode
        csv_path = os.path.join(path, f"{mode_name}_paths.csv")
        logger(f"Reading file list from {csv_path}")
        self.data_paths = pd.read_csv(csv_path, header=None, names=["path"])

        # Stats for Z-norm
        stats_path = os.path.join(path, "stats.pkl")
        if z_norm:
            logger("Loading normalization statistics")
            with open(stats_path, "rb") as handle:
                stats = pickle.load(handle)
            self.mean = stats[:, 0][None, :, None, None]
            self.std = stats[:, 1][None, :, None, None]

        logger(f"Crop size: {crop_size}")
        logger(f"Grid: {self.grid_size} x {self.grid_size}")
        logger(f"Total crops per patch: {self.total_crops}")

        logger("Dataset ready.")

    def __len__(self):
        if self.mode != 'test':
            return len(self.data_paths) * self.total_crops
        return len(self.data_paths)

    def _load_sample(self, index):
        p = self.data_paths.iloc[index].path.replace("data_IJGI18/datasets/full/240pkl/", "")#[1:]
        abs_path = os.path.join(self.path, p)

        with open(abs_path, "rb") as f:
            sample = pickle.load(f, encoding="latin1")

        # Upsample S2 20m -> 10m
        x10 = torch.from_numpy(sample["x10"]).float().permute(0, 3, 1, 2)
        H, W = x10.shape[-2:]

        x20 = torch.from_numpy(sample["x20"]).float().permute(0, 3, 1, 2)
        x20 = F.interpolate(x20, size=(H, W), mode="bilinear", align_corners=False)

        data = torch.cat([x10, x20], dim=1)  # [T, C, H, W]
        dates = torch.from_numpy(sample["day"] + 1)  # shift same as PASTIS

        # Label remapping
        label = torch.from_numpy(sample["labels"])[0]  # H×W
        new_label = torch.full_like(label, self.void_label)
        not_done = torch.ones_like(label).bool()

        for v in label.unique():
            mask = (label == v) & not_done
            if int(v) in remap_label_dict:
                new_label[mask] = remap_label_dict[int(v)]
            not_done[mask] = False

        new_label[new_label == self.void_label] = self.ignore_index

        return data, dates, new_label

    def __getitem__(self, index):
        # Identify patch
        patch_id = index // self.total_crops if self.mode != 'test' else index
        crop_idx = index % self.total_crops

        data, dates, label = self._load_sample(patch_id)

        # Select crop if not full patch mode
        if self.mode != 'test':
            row = crop_idx // self.grid_size
            col = crop_idx % self.grid_size
            s1, e1 = row * self.crop_size, (row + 1) * self.crop_size
            s2, e2 = col * self.crop_size, (col + 1) * self.crop_size

            data = data[:, :, s1:e1, s2:e2]
            label = label[s1:e1, s2:e2]

        # Temporal drop
        if self.mode == 'train' and self.temp_drop_rate is not None:
            t_min, t_max = self.temp_drop_rate
            T = data.shape[0]
            drop = np.random.uniform(t_min, t_max)
            keep = int(T * (1 - drop))
            idx = sorted(np.random.choice(T, keep, replace=False))
            data = data[idx]
            dates = dates[idx]

        # Normalization
        if self.z_norm:
            data = (data - self.mean) / self.std
        else:
            data = data / self.max_val

        # Match PASTIS output format
        patch_tensor = torch.tensor(patch_id, dtype=torch.int32)

        return data, dates, label, patch_tensor
