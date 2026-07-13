from typing import Literal, Optional
import datetime as dt
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import torch
from torch.utils import data
from io import StringIO


class PASTISPixelSet(data.Dataset):
    def __init__(
        self,
        path: str,
        fold: Literal[1, 2, 3, 4, 5],
        mode: Literal["train", "val", "test"],
        reference_date: str,  # "2018-09-01"
        nbins: int,
        z_norm: bool,
        ignore_index: int,
        temp_drop_rate: Optional[float],
        logger=None,
        **kwargs,
    ):
        super(PASTISPixelSet, self).__init__()

        assert mode in ["train", "val", "test"], f"Invalid mode: {mode}"
        assert 1 <= fold <= 5, f"Invalid fold: {fold}"
        assert temp_drop_rate is None or 0 <= temp_drop_rate < 1, "Drop rate must be in [0,1)"

        logger = logger.info if logger is not None else print

        fold_sequence = [
            [[1, 2, 3], [4], [5]],
            [[2, 3, 4], [5], [1]],
            [[3, 4, 5], [1], [2]],
            [[4, 5, 1], [2], [3]],
            [[5, 1, 2], [3], [4]],
        ]
        folds = fold_sequence[fold - 1][["train", "val", "test"].index(mode)]

        logger(f"Loading {mode} fold {fold}: {folds}")

        # Configs
        self.path = path
        self.ignore_index = ignore_index
        self.reference_date = dt.datetime(*map(int, reference_date.split("-")))
        self.max_val = 65535
        self.temp_drop_rate = temp_drop_rate
        self.nbins = nbins
        self.z_norm = z_norm
        self.mode = mode

        # meta_parcel
        self.metadata = pd.read_csv(os.path.join(path, "metadata_parcel.csv"))
        self.metadata = self.metadata[self.metadata.Fold.isin(folds)]

        # meta_patch
        self.geo_df = gpd.read_file(os.path.join(path, "metadata.geojson"))
        self.geo_df = self.geo_df.set_index('ID_PATCH')

        if self.z_norm:
            logger("Calculating mean and std for Z Norm.")
            stats_pth = os.path.join(path, "NORM_PARCEL_S2_set.json")
            stats_df = pd.read_json(stats_pth)
            # selected_folds = fold_sequence[fold - 1][0]
            # selected_folds = folds if folds is not None else range(1, 6)
            selected_folds = list(range(1, 6))
            logger(f"Standardize by {selected_folds}")

            self.mean = (
                np.stack([stats_df[f"Fold_{f}"]["mean"]
                         for f in selected_folds])
                .astype(np.float32)
                .mean(axis=0)[None, :, None]
            )
            self.std = (
                np.stack([stats_df[f"Fold_{f}"]["std"]
                         for f in selected_folds])
                .astype(np.float32)
                .mean(axis=0)[None, :, None]
            )

        logger("Dataset ready.")

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int):
        row = self.metadata.iloc[index]
        id_patch = int(row.ID_PATCH)
        id_parcel = int(row.ID_PARCEL)
        label = int(row.Label) - 1  # labels starts from 0

        path_data = os.path.join(self.path, "DATA_S2", f"S2_{id_parcel}.npy")
        data = np.load(path_data)
        data = np.clip(data, 0, self.max_val).astype(np.float32)
        dates = self.prepare_dates(self.geo_df.loc[id_patch]["dates-S2"])

        T, C, N = data.shape
        if self.mode == "train" and self.temp_drop_rate is not None:
            keep_mask = np.random.rand(T) > self.temp_drop_rate
            if not np.any(keep_mask):
                keep_mask[np.random.randint(0, T)] = True
            data = data[keep_mask]
            dates = dates[keep_mask]

        if self.z_norm:
            data = (data - self.mean) / self.std
        else:
            data = data / self.max_val

        bin_size = N // self.nbins if N >= self.nbins else 1
        num_pixels = bin_size * self.nbins
        pixel_idx = np.random.choice(
            N, size=num_pixels, replace=False if N >= num_pixels else True
        )
        data = data[:, :, pixel_idx]
        data = data.reshape(len(dates), C, self.nbins, bin_size).mean(axis=-1)

        # Converte para tensores
        data = torch.from_numpy(data)  # .transpose(0, 1)  # [C, T, nbins]
        dates = torch.from_numpy(dates + 1)
        label = torch.tensor(label, dtype=torch.int64)
        id_parcel = torch.tensor(id_parcel, dtype=torch.int32)

        return data, dates, label, id_parcel

    def prepare_dates(self, date_dict) -> np.ndarray:
        d = pd.read_json(StringIO(date_dict), orient='index')
        d = d[0].apply(
            lambda x: (
                dt.datetime(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:]))
                - self.reference_date
            ).days
        )
        return d.values
