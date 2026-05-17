import torchvision.transforms as T


CIFAR_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR_STD = (0.2675, 0.2565, 0.2761)


def get_transforms(train: bool) -> T.Compose:
    if train:
        # Not too aggressive: the optimizer compares losses by finite differences,
        # so I did not want very noisy augmentations.
        return T.Compose(
            [
                T.Resize(256),
                T.RandomCrop(224),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08, hue=0.02),
                T.ToTensor(),
                T.Normalize(CIFAR_MEAN, CIFAR_STD),
                T.RandomErasing(p=0.10, scale=(0.02, 0.08), ratio=(0.3, 3.3), value="random"),
            ]
        )

    return T.Compose(
        [
            T.Resize(224),
            T.ToTensor(),
            T.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
