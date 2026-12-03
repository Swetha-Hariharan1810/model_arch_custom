from fairseq.data import data_utils

import numpy as np
import torch

from . import BaseWrapperDataset


class OneHotMaskDataset(BaseWrapperDataset):
    def __init__(self, dataset, bos_idx, length):
        super().__init__(dataset)
        self.bos_idx = bos_idx
        self.length = length

    def __getitem__(self, index):
        item = self.dataset[index]
        bos_mask = item == self.bos_idx
        if torch.is_tensor(item):
            mask = torch.zeros((len(item), self.length))
            for j, k in enumerate(bos_mask.nonzero(as_tuple=True)[0]):
                if j >= self.length:
                    break
                mask[k, j] = 1
            return mask
        else:
            mask = np.zeros((len(item), self.length))
            for j, k in enumerate(bos_mask.nonzero()):
                if j >= self.length:
                    break
                mask[k, j] = 1
            return mask

    def __len__(self):
        return len(self.dataset)

    def collater(self, samples):
        size = max(v.size(0) for v in samples)
        res = samples[0].new(len(samples), size, self.length).fill_(0)
        for i, v in enumerate(samples):
            res[i][:len(v)].copy_(v)
        return res

    def size(self, index):
        return self.length
