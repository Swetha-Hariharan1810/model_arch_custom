import numpy as np
import torch

from . import BaseWrapperDataset


class ClipDataset(BaseWrapperDataset):

    def __init__(self, dataset, max_length=512):
        super().__init__(dataset)
        self.max_length = max_length
        self._sizes = np.clip(dataset.sizes, 0, self.max_length)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        if item.size(-1) > self._sizes[idx]:
            item = item[:self._sizes[idx]]
        return item

    @property
    def sizes(self):
        return self._sizes

    def num_tokens(self, index):
        n = self.dataset.num_tokens(index)
        return min(n, self.max_length)

    def size(self, index):
        n = self.dataset.size(index)
        return min(n, self.max_length)
