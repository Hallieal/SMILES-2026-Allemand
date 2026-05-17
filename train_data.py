from collections import defaultdict

import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset

from augmentation import get_transforms


USE_TRAIN_SUBSET_ONLY = True
N_PER_CLASS = 80  # 100 * 80 = 8000, under the 8192 sample limit


def _balanced_indices(targets, n_per_class):
    cnt = defaultdict(int)
    out = []

    # CIFAR100 is ordered enough that taking the first N per class is fine and
    # deterministic. I preferred this to random subset selection.
    for i, y in enumerate(targets):
        y = int(y)
        if cnt[y] < n_per_class:
            out.append(i)
            cnt[y] += 1
        if len(cnt) == 100 and min(cnt.values()) >= n_per_class:
            break

    return out


def get_train_dataset_loader(data_dir, batch_size, generator_train):
    assert USE_TRAIN_SUBSET_ONLY

    full_train = datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=get_transforms(train=True),
    )

    idx = _balanced_indices(full_train.targets, N_PER_CLASS)
    train_data = Subset(full_train, idx)

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=generator_train,
    )

    return train_data, train_loader
