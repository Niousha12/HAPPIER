import pickle
from os.path import join, isdir

import numpy as np
import torch
from PIL import Image

import happier.lib as lib
from happier.datasets.base_dataset import BaseDataset


class CIFAR100Dataset(BaseDataset):
    """
    CIFAR-100 with its native 2-level hierarchy: 100 fine classes grouped into 20 superclasses.
    labels[:, 0] = fine label, labels[:, 1] = coarse (superclass) label, as for SOP / iNat-base.

    split='closed': the standard CIFAR-100 split (50k train / 10k test, same 100 classes in both).
    split='open'  : open-set image-retrieval protocol, as used for SOP / iNat in the paper: the 60k
                    images are pooled and, inside every superclass, the first `num_train_fine_per_coarse`
                    fine classes are used for training and the remaining ones for testing. All 20
                    superclasses appear in both splits, so the coarse level stays meaningful at test time.
    """

    HIERARCHY_LEVEL = 2

    def __init__(
        self,
        data_dir,
        mode,
        transform=None,
        split='closed',
        num_train_fine_per_coarse=3,
        download=True,
        **kwargs,
    ):
        assert split in ['closed', 'open'], f"Unknown split {split}"
        if mode not in ['train', 'test', 'all']:
            raise ValueError(f"Mode unrecognized {mode}")

        self.data_dir = lib.expand_path(data_dir)
        self.mode = mode
        self.transform = transform
        self.split = split
        self.num_train_fine_per_coarse = num_train_fine_per_coarse

        root = join(self.data_dir, 'cifar-100-python')
        if not isdir(root):
            if not download:
                raise FileNotFoundError(f"{root} not found, set dataset.kwargs.download=True")
            from torchvision.datasets import CIFAR100
            CIFAR100(self.data_dir, train=True, download=True)

        data = {splt: self._load(join(root, splt)) for splt in ['train', 'test']}

        if split == 'closed':
            parts = ['train', 'test'] if mode == 'all' else [mode]
            images = np.concatenate([data[p][0] for p in parts])
            labels = np.concatenate([data[p][1] for p in parts])
        else:
            images = np.concatenate([data['train'][0], data['test'][0]])
            labels = np.concatenate([data['train'][1], data['test'][1]])
            train_fine = set()
            for coarse in np.unique(labels[:, 1]):
                fines = np.unique(labels[labels[:, 1] == coarse, 0])
                train_fine.update(sorted(fines.tolist())[:num_train_fine_per_coarse])
            is_train = np.isin(labels[:, 0], list(train_fine))
            if mode != 'all':
                keep = is_train if mode == 'train' else ~is_train
                images, labels = images[keep], labels[keep]

        self.images = images
        self.labels = lib.set_labels_to_range(labels)
        # BaseDataset uses len(self.paths); images are kept in memory
        self.paths = [f"cifar100/{mode}/{i}" for i in range(len(self.images))]
        # relevance cache must not be shared between the closed and open test sets
        self.CACHE_FILE = f"CIFAR100_{split}_" + BaseDataset.CACHE_FILE

        super().__init__(**kwargs)

    @staticmethod
    def _load(path):
        with open(path, 'rb') as f:
            entry = pickle.load(f, encoding='latin1')
        images = entry['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = np.stack([entry['fine_labels'], entry['coarse_labels']], axis=1)
        return images, labels

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        if self.transform:
            img = self.transform(img)

        out = {"image": img, "label": torch.tensor(self.labels[idx, :]), "path": self.paths[idx], "index": idx}
        if self.relevances is not None:
            out["relevance"] = self.relevances[idx, :]
        return out

    @property
    def my_sub_repr(self,):
        return f"    split={self.split},\n    num_fine={len(np.unique(self.labels[:, 0]))},\n    num_coarse={len(np.unique(self.labels[:, 1]))},\n"
