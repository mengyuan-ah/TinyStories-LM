from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np

class MemmapDataset(Dataset):
    def __init__(self, data_array, context_length):
        super().__init__()
        self.data = data_array
        self.context_length = context_length

    def __len__(self):
        # The number of possible starting points for a sequence
        return len(self.data) - self.context_length

    def __getitem__(self, idx):
        # Get a single chunk of data
        x = torch.from_numpy(self.data[idx : idx + self.context_length].astype(np.int64))
        y = torch.from_numpy(self.data[idx + 1 : idx + 1 + self.context_length].astype(np.int64))
        return x, y