from fairseq.data import data_utils

import numpy as np
import torch

from . import BaseWrapperDataset


class NumSentenceDataset(BaseWrapperDataset):

    def __init__(self, dataset, eos_idx, length):
        super().__init__(dataset)
        self.eos_idx = eos_idx
        self.length = length

    def __getitem__(self, index):
        item = self.dataset[index]
        n_sentence = (item == self.eos_idx).sum(-1).item() + 1 # 1 for bos
        if torch.is_tensor(item):
            mask = torch.ones(self.length, dtype=bool)
            mask[:n_sentence] = 0
            return mask
        else:
            mask = np.ones(self.length, dtype=bool)
            mask[:n_sentence] = 0
            return mask

    def __len__(self):
        return len(self.dataset)

    def collater(self, samples):
        return data_utils.collate_tokens(samples, 1, left_pad=False)

    def size(self, index):
        return self.length