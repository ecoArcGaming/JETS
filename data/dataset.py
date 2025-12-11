import os
import torch
import numpy as np
from torch.utils.data import Dataset
from abc import ABC, abstractmethod
import pandas as pd
import pickle
import gc


class EHIMTSDataset(Dataset, ABC):
    """
    Base class for IMTS datasets.
    Defines the interface for training, you should implement this for your own dataset.
    """

    @abstractmethod
    def __init__(self, *args, **kwargs):
        """
        Initialize the dataset.
        Must set:
        - self.N: total number of samples
        - self.splits: dictionary with 'train' and 'val' (and optionally 'test') split indices
        - self.triplets: list of triplet arrays, each of shape (seq_len, 3) with [time, variable_id, value]
        - self.y: (optional) target array for finetuning, shape (N,) or (N, num_targets)
        - self.target_columns: (optional) list of target column names
        """
        super().__init__()

    @abstractmethod
    def __len__(self):
        """Return total number of samples."""
        pass

    @abstractmethod
    def __getitem__(self, idx):
        """
        Return triplet tensor for given index.
        
        For pretraining:
            Returns: torch.FloatTensor of shape (seq_len, 3) with columns [time, variable_id, value]
        
        For finetuning:
            Returns: (triplets, labels) tuple where:
                - triplets: torch.FloatTensor of shape (seq_len, 3)
                - labels: torch.FloatTensor of shape (1,) or (num_targets,)
        """
        pass


def collate_triplets(batch):
    """
    Custom collate function for IMTS triplets.
    Pads sequences to same length and returns padding masks.
    """
    if isinstance(batch[0], tuple):
        # Finetuning case: (triplets, labels)
        triplets, labels = zip(*batch)
        labels = torch.stack(labels)
    else:
        # Pretraining case: just triplets
        triplets = batch
        labels = None

    # Find max sequence length in batch
    max_len = max(len(seq) for seq in triplets)

    # Pad sequences and create masks
    padded_triplets = []
    padding_masks = []

    for seq in triplets:
        seq_len = len(seq)
        seq_tensor = torch.FloatTensor(seq)

        # Create padding mask: True for real tokens, False for padding
        mask = torch.ones(seq_len, dtype=torch.bool)

        if seq_len < max_len:
            # Pad with zeros
            padding = torch.zeros(max_len - seq_len, 3)
            seq_tensor = torch.cat([seq_tensor, padding], dim=0)

            # Extend mask with False for padded positions
            padding_mask = torch.zeros(max_len - seq_len, dtype=torch.bool)
            mask = torch.cat([mask, padding_mask], dim=0)

        padded_triplets.append(seq_tensor)
        padding_masks.append(mask)

    triplets_tensor = torch.stack(padded_triplets)
    padding_mask = torch.stack(padding_masks)

    if labels is not None:
        return triplets_tensor, padding_mask, labels
    else:
        return triplets_tensor, padding_mask