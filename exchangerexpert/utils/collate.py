from typing import Tuple, List
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence


def collate_pastis(
        batch: List[Tuple[Tensor, Tensor, Tensor, Tensor]],
        pad_value: int = 0
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Collates variable-length temporal sequences with padding masks.

    Input batch elements:
    0: data (Tensor[T, 10, 128, 128])  # Time, channels, height, width
    1: dates (Tensor[T])               # Temporal positions
    2: label (Tensor[128, 128])        # Ground truth
    3: field_id (Tensor[1])            # Field identifier

    Processing:
    - Pads data/dates to max temporal length (T_max)
    - Adds mask channels indicating padded positions
    - Stacks labels and field IDs

    Returns tuple
    """

    data, date_positions, labels, field_ids = zip(*batch)

    # shape: [B, T_max, 10, 128, 128]
    padded_tensors = pad_sequence(
        data, batch_first=True, padding_value=pad_value)
    padded_dates = pad_sequence(
        date_positions, batch_first=True, padding_value=pad_value)  # shape: [B, T_max]

    B, T_max, C, H, W = padded_tensors.shape

    lengths = torch.tensor([d.size(0) for d in data],
                           device=padded_tensors.device)
    time_indices = torch.arange(T_max, device=padded_tensors.device)
    mask = (time_indices.unsqueeze(0) >=
            lengths.unsqueeze(1))  # shape: [B, T_max]

    pad_mask = mask.to(
        padded_tensors.dtype).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W).bool()

    temporal_mask = mask.bool()

    labels = torch.stack(labels)
    field_ids = torch.stack(field_ids)

    return padded_tensors, padded_dates, temporal_mask, pad_mask, labels, field_ids


def collate_pastis_pixelset(
    batch: List[Tuple[Tensor, Tensor, Tensor, Tensor]],
    pad_value: int = 0
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Collates variable-length temporal sequences with padding masks for PASTISPixelSet.

    Input batch elements:
    0: data (Tensor[T, C, nbins])   # Time, channels, nbins
    1: dates (Tensor[T])            # Temporal positions
    2: label (Tensor[])             # Class label (scalar)
    3: field_id (Tensor[])          # Field identifier

    Processing:
    - Pads data/dates to max temporal length (T_max)
    - Adds mask channels indicating padded positions
    - Stacks labels and field IDs

    Returns tuple
    -------
    padded_tensors: Tensor[B, T_max, C, nbins]
    padded_dates:   Tensor[B, T_max]
    temporal_mask:  Tensor[B, T_max]   (1 if padded, 0 if valid)
    pad_mask:       Tensor[B, T_max, nbins]
    labels:         Tensor[B]
    field_ids:      Tensor[B]
    """

    data, date_positions, labels, field_ids = zip(*batch)

    padded_tensors = pad_sequence(
        data, batch_first=True, padding_value=pad_value)
    padded_dates = pad_sequence(
        date_positions, batch_first=True, padding_value=pad_value)

    B, T_max, C, nbins = padded_tensors.shape

    lengths = torch.tensor([d.size(0) for d in data],
                           device=padded_tensors.device)
    time_indices = torch.arange(T_max, device=padded_tensors.device)
    mask = (time_indices.unsqueeze(0) >= lengths.unsqueeze(1))  # [B, T_max]

    temporal_mask = mask.bool()

    pad_mask = mask.to(
        padded_tensors.dtype).unsqueeze(-1).expand(-1, -1, nbins).bool()

    labels = torch.stack(labels)
    field_ids = torch.stack(field_ids)

    return padded_tensors, padded_dates, temporal_mask, pad_mask, labels, field_ids
