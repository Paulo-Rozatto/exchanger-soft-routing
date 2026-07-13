from typing import Literal, Optional

import datetime as dt
import json
import os
import zarr

import numpy as np
import pandas as pd
import geopandas as gpd

import torch
from torch.utils import data


class PASTIS(data.Dataset):
    def __init__(
        self,
        path: str,
        fold: Literal[1, 2, 3, 4, 5],
        mode: Literal['train', 'val', 'test'],
        reference_date: str,  # '2018-09-01',
        crop_size: int,
        z_norm: bool,
        ignore_index: int,
        temp_drop_rate: Optional[float],
        logger=None,
        **kwargs
    ):
        super(PASTIS, self).__init__()

        assert mode in ['train', 'val', 'test']
        f"Mode '{mode}' is invalid. It must be one of ['train', 'val', 'test']"

        assert fold >= 1 and fold <= 5
        f"Invalid fold number '{fold}'. Fold must be >=1 and <= 5."

        assert 128 % crop_size == 0
        f"Crop size must be a divisor of 128."

        assert temp_drop_rate is None or temp_drop_rate >= 0 and temp_drop_rate < 1
        f"Temporal drop rate should be in interval [0,1) or be None."

        logger = logger.info if logger is not None else print

        fold_sequence = [
            [[1, 2, 3], [4], [5]],
            [[2, 3, 4], [5], [1]],
            [[3, 4, 5], [1], [2]],
            [[4, 5, 1], [2], [3]],
            [[5, 1, 2], [3], [4]],
        ]

        folds = fold_sequence[fold - 1][['train', 'val', 'test'].index(mode)]

        logger(f"Loading {mode} fold {fold}: {folds}")

        self.z_norm = z_norm
        self.ignore_index = ignore_index
        self.temp_drop_rate = temp_drop_rate
        self.mode = mode
        self.void_label = 19
        self.max_val = 65535

        self.crop_size = crop_size
        self.grid_size = 128 // crop_size
        self.total_crops = self.grid_size * self.grid_size

        logger(f"Crop size: {crop_size}")
        logger(f"Grid {self.grid_size}x{self.grid_size}")
        logger(f"Total crops: {self.total_crops}")

        self.meta_patch = gpd.read_file(
            os.path.join(path, "metadata.geojson")
        )
        self.meta_patch.index = self.meta_patch["ID_PATCH"].astype(int)
        self.meta_patch.sort_index(inplace=True)

        self.reference_date = dt.datetime(*map(int, reference_date.split("-")))

        self.date_range = np.array(range(-200, 600))

        dates = self.meta_patch["dates-S2"]
        date_table = pd.DataFrame(
            index=self.meta_patch.index, columns=self.date_range, dtype=int
        )

        path_zarr_data = os.path.join(path, "DATA_S2_ZARR")
        path_zarr_annt = os.path.join(path, "ANNOTATIONS_ZARR")

        store_data = zarr.DirectoryStore(path_zarr_data)
        store_annt = zarr.DirectoryStore(path_zarr_annt)

        self.read_data = zarr.open_group(store_data, mode="r")
        self.read_annt = zarr.open_group(store_annt, mode="r")

        logger("Loading S2 metadata.")

        for pid, date_seq in dates.items():
            if type(date_seq) == str:
                date_seq = json.loads(date_seq)
            d = pd.DataFrame().from_dict(date_seq, orient="index")
            d = d[0].apply(
                lambda x: (
                    dt.datetime(int(str(x)[:4]), int(
                        str(x)[4:6]), int(str(x)[6:]))
                    - self.reference_date
                ).days
            )
            date_table.loc[pid, d.values] = 1
        date_table = date_table.fillna(0)
        self.date_table = {
            index: np.array(list(d.values()))
            for index, d in date_table.to_dict(orient="index").items()
        }
        logger("Metadata loading done.")

        self.meta_patch = self.meta_patch[self.meta_patch.Fold.isin(
            folds)]

        if self.z_norm:
            logger("Calculating mean and std for Z Norm.")

            stats_pth = os.path.join(path, f'NORM_S2_patch.json')
            stats_df = pd.read_json(stats_pth)
            # selected_folds = folds if folds is not None else range(1, 6)
            # selected_folds = fold_sequence[fold - 1][0]
            selected_folds = list(range(1, 6))
            logger(f"Standardize by {selected_folds}")

            self.mean = np.stack(
                [stats_df[f'Fold_{f}']['mean'] for f in selected_folds]
            ).astype(np.float32).mean(axis=0)[None, :, None, None]

            self.std = np.stack(
                [stats_df[f'Fold_{f}']['std'] for f in selected_folds]
            ).astype(np.float32).mean(axis=0)[None, :, None, None]
        logger("Dataset ready.")

    def __len__(self) -> int:
        if self.mode != 'test':
            return len(self.meta_patch) * self.total_crops
        return len(self.meta_patch)

    def get_dates(self, id_patch):
        return self.date_range[np.where(self.date_table[id_patch] == 1)[0]]

    def __getitem__(self, index: int):
        id_patch = self.meta_patch.iloc[
            index // self.total_crops if self.mode != 'test' else index
        ]['ID_PATCH']

        if self.mode == 'train':
            index %= self.total_crops
            rand1 = index // self.grid_size
            rand2 = index % self.grid_size

            start1, end1 = self.crop_size * rand1, self.crop_size * (rand1 + 1)
            start2, end2 = self.crop_size * rand2, self.crop_size * (rand2 + 1)

            data = self.read_data[f'S2_{id_patch}.zarr'][:,
                                                         :, start1:end1, start2:end2]
            label = self.read_annt[f'TARGET_{id_patch}.zarr'][0,
                                                              start1:end1, start2:end2].astype(np.int8)
        else:
            data = self.read_data[f'S2_{id_patch}.zarr'][:,
                                                         :, :self.crop_size, :self.crop_size]
            label = self.read_annt[f'TARGET_{id_patch}.zarr'][0,
                                                              :self.crop_size, :self.crop_size].astype(np.int8)

        data = np.clip(data, 0, self.max_val).astype(np.float32)
        label[label == self.void_label] = self.ignore_index
        dates = self.date_range[np.where(
            self.date_table[id_patch] == 1)[0]] + 1

        if self.mode == 'train' and self.temp_drop_rate is not None:
            T = data.shape[0]
            keep_mask = np.random.rand(T) > self.temp_drop_rate

            if not np.any(keep_mask):
                keep_mask[np.random.randint(0, T)] = True

            data = data[keep_mask]
            dates = dates[keep_mask]

        if self.z_norm:
            data = (data - self.mean) / self.std
        else:
            data = data / self.max_val

        data = torch.from_numpy(data)
        dates = torch.from_numpy(dates)
        label = torch.from_numpy(label)
        id_patch = torch.tensor(id_patch, dtype=torch.int32)

        return data, dates, label, id_patch
