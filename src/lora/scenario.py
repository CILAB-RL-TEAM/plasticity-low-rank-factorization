from torchvision import datasets, transforms

from src.common.const import DATA_DIR
from src.common.scenario import Scenario


def get_transform(size: int, aug: bool, statistics: tuple):
    mean, std = statistics
    transform = [
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ]
    if aug:
        transform.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(size=size, padding=4),
        ])

    return transforms.Compose(transform)


class CIFAR10(Scenario):
    def _get_dataset(self):
        size = 224
        train_mean, train_std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        test_mean, test_std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        train_transform = get_transform(
            size=size,
            aug=self.aug,
            statistics=(train_mean, train_std),
        )
        test_transform = get_transform(
            size=size,
            aug=False,
            statistics=(test_mean, test_std),
        )

        # Load datasets
        train_dataset = datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=train_transform)
        test_dataset = datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=test_transform)

        return train_dataset, test_dataset, 10

    @property
    def shape(self):
        return [3, 224, 224]


class CIFAR100(Scenario):
    def _get_dataset(self):
        size = 224
        train_mean = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
        train_std = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)
        test_mean = (0.5088964127604166, 0.48739301317401956, 0.44194221124387256)
        test_std = (0.2682515741720801, 0.2573637364478126, 0.2770957707973042)
        train_transform = get_transform(
            size=size,
            aug=self.aug,
            statistics=(train_mean, train_std)
        )
        test_transform = get_transform(
            size=size,
            aug=False,
            statistics=(test_mean, test_std)
        )

        # Load datasets
        train_dataset = datasets.CIFAR100(root=DATA_DIR, train=True, download=True, transform=train_transform)
        test_dataset = datasets.CIFAR100(root=DATA_DIR, train=False, download=True, transform=test_transform)

        return train_dataset, test_dataset, 100

    @property
    def shape(self):
        return [3, 224, 224]


SCENARIOS = {
    "CIFAR10": CIFAR10,
    "CIFAR100": CIFAR100,
}