from abc import ABC, abstractmethod
from typing import Union, Literal
import os
import requests
from io import BytesIO
import zipfile
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.common.const import DATA_DIR


def get_transform(size: int, aug: bool, statistics):
    mean, std = statistics
    transform = [
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ]
    if aug:
        transform.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(size=size, padding=4),
        ])

    return transforms.Compose(transform)


class Scenario(ABC):
    _train_datasets = None
    _test_dataset = None
    total_num_classes = None

    def __init__(
        self,
        mode: Literal["sample", "class"] = 'sample',
        n_chunks: int = 10,
        train_access: Literal["full", "limited"] = "full",
        test_access: Literal["full", "limited"] = "full",
        aug: bool = False,
        seed: int = 0,
    ):
        self.mode = mode
        self.aug = aug
        self.n_chunks = n_chunks
        self.stage = 0
        self.seed = seed

        self._init_dataset(train_access, test_access)

    @abstractmethod
    def _get_dataset(self):
        pass

    def _init_dataset(
        self,
        train_access: str,
        test_access: str,
    ):
        train_dataset, test_dataset, total_num_classes = self._get_dataset()
        self.total_num_classes = total_num_classes

        n_train_data = len(train_dataset)
        n_test_data = len(test_dataset)

        self.total_n_train_data = n_train_data
        self.total_n_test_data = n_test_data

        np.random.seed(self.seed)
        self._train_datasets = []
        self._test_datasets = []
        if self.mode == "sample":  # sample-incremental setting
            train_indices = np.random.permutation(n_train_data)
            test_indices = np.arange(n_test_data)
            train_chunk_size = n_train_data // self.n_chunks
            for i in range(self.n_chunks):
                train_start_idx = i * train_chunk_size if train_access == 'limited' else 0
                chunk_train_indices = train_indices[train_start_idx:(i + 1) * train_chunk_size]
                train_subset = Subset(train_dataset, chunk_train_indices)
                test_subset = Subset(test_dataset, test_indices)  # Use all test indices
                self._train_datasets.append(train_subset)
                self._test_datasets.append(test_subset)
        elif self.mode == "class":  # class-incremental setting
            classes = np.random.permutation(range(len(train_dataset.classes)))
            n_class = len(classes) // self.n_chunks
            for i in range(self.n_chunks):
                train_start_idx = i * n_class if train_access == 'limited' else 0
                test_start_idx = i * n_class if test_access == 'limited' else 0
                chunk_train_indices = np.where(np.isin(train_dataset.targets, classes[train_start_idx:(i + 1) * n_class]))[0]
                chunk_test_indices = np.where(np.isin(test_dataset.targets, classes[test_start_idx:(i + 1) * n_class]))[0]
                train_subset = Subset(train_dataset, chunk_train_indices)
                test_subset = Subset(test_dataset, chunk_test_indices)
                self._train_datasets.append(train_subset)
                self._test_datasets.append(test_subset)
        else:
            raise ValueError(f"Invalid mode: {self.mode}. Choose from ['sample', 'class']")

    def set_stage(self, stage: int, batch_size: int = 64):
        if 0 <= stage < self.n_chunks:
            self.stage = stage
        else:
            raise ValueError(f"Stage should be in [0, {self.n_chunks})")

        return DataLoader(self._train_datasets[self.stage], batch_size=batch_size, shuffle=True)

    def test(self, model: nn.Module, device: Union[torch.device, str]) -> float:
        model.eval()
        test_loader = DataLoader(self._test_datasets[self.stage], batch_size=64, shuffle=False)
        correct = 0
        total = 0
        with torch.no_grad():
            for (images, labels) in test_loader:
                images, labels = images.to(device), labels.to(device)

                # forward
                outputs = model(images)

                # calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

    @property
    @abstractmethod
    def shape(self):
        pass

    @property
    def classes(self):
        test_subset = self._test_datasets[self.stage]
        targets = np.array(test_subset.dataset.targets)[test_subset.indices]
        classes = [key for key, value in test_subset.dataset.class_to_idx.items() if value in np.unique(targets)]
        return classes


class MNIST(Scenario):
    def _get_dataset(self):
        size = 28
        stat = ((0.1307,), (0.3081,))
        train_transform = get_transform(
            size=size,
            aug=self.aug,
            statistics=stat,
        )
        test_transform = get_transform(
            size=size,
            aug=False,
            statistics=stat,
        )

        # Load datasets
        train_dataset = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=train_transform)
        test_dataset = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=test_transform)

        return train_dataset, test_dataset, 10

    @property
    def shape(self):
        return [1, 28, 28]


class EMNIST(Scenario):
    def _get_dataset(self):
        size = 28
        stat = ((0.1307,), (0.3081,))
        train_transform = get_transform(
            size=size,
            aug=self.aug,
            statistics=stat
        )
        test_transform = get_transform(
            size=size,
            aug=False,
            statistics=stat
        )

        # Load dataset
        datasets.EMNIST.url = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
        train_dataset = datasets.EMNIST(root=DATA_DIR, train=True, download=True, transform=train_transform, split='balanced')
        test_dataset = datasets.EMNIST(root=DATA_DIR, train=False, download=True, transform=test_transform, split='balanced')

        return train_dataset, test_dataset, 47

    @property
    def shape(self):
        return [1, 28, 28]


class SVHN(Scenario):
    def _get_dataset(self):
        size = 32
        train_mean, train_std = (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
        test_mean, test_std = (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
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
        train_dataset = datasets.SVHN(root=DATA_DIR, split='train', download=True, transform=train_transform)
        test_dataset = datasets.SVHN(root=DATA_DIR, split='test', download=True, transform=test_transform)
        train_dataset.classes = list(range(1, 10+1))
        test_dataset.classes = list(range(1, 10+1))
        train_dataset.class_to_idx = {str(i): i % 10 for i in train_dataset.classes}
        test_dataset.class_to_idx = {str(i): i % 10 for i in test_dataset.classes}
        train_dataset.targets = train_dataset.labels
        test_dataset.targets = test_dataset.labels

        return train_dataset, test_dataset, 10

    @property
    def shape(self):
        return [3, 32, 32]


class CIFAR10(Scenario):
    def _get_dataset(self):
        size = 32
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
        return [3, 32, 32]


class CIFAR100(Scenario):
    def _get_dataset(self):
        size = 32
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
        return [3, 32, 32]


class TinyImageNet(Scenario):
    def _get_dataset(self):
        size = 64
        train_mean, train_std = (0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)
        test_mean, test_std = (0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)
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

        # Dataset directories
        root_dir = DATA_DIR
        train_dir = os.path.join(root_dir, 'tiny-imagenet-200', 'train')
        val_dir = os.path.join(root_dir, 'tiny-imagenet-200', 'val')
        if not os.path.exists(train_dir) or not os.path.exists(val_dir):
            # Download Tiny ImageNet dataset
            response = requests.get("http://cs231n.stanford.edu/tiny-imagenet-200.zip")
            if response.status_code == 200:
                with zipfile.ZipFile(BytesIO(response.content)) as zip_ref:
                    zip_ref.extractall(root_dir)
            else:
                raise Exception(f"Failed to download dataset, status code: {response.status_code}")

            # Create train and validation directories
            os.makedirs(train_dir, exist_ok=True)
            os.makedirs(val_dir, exist_ok=True)

            # Separate validation images into separate sub-folders
            val_annotations_file = os.path.join(root_dir, 'tiny-imagenet-200', 'val', 'val_annotations.txt')
            val_images_dir = os.path.join(root_dir, 'tiny-imagenet-200', 'val', 'images')

            # Read validation annotations
            with open(val_annotations_file, 'r') as f:
                data = f.readlines()

            val_img_dict = {}
            for line in data:
                words = line.split('\t')
                val_img_dict[words[0]] = words[1]

            # Create directories and move images
            val_counters = {label: 0 for label in set(val_img_dict.values())}
            for image, label in val_img_dict.items():
                folder_path = os.path.join(val_dir, label)
                os.makedirs(folder_path, exist_ok=True)
                os.makedirs(os.path.join(folder_path, 'images'), exist_ok=True)

                val_counters[label] += 1
                os.rename(os.path.join(val_images_dir, image),
                          os.path.join(folder_path, label + f'_{val_counters[label]}.JPEG'))

                os.rmdir(os.path.join(folder_path, 'images'))
            os.rmdir(os.path.join(val_dir, 'images'))

        # Load datasets
        train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
        test_dataset = datasets.ImageFolder(root=val_dir, transform=test_transform)

        return train_dataset, test_dataset, 200

    @property
    def shape(self):
        return [3, 64, 64]


SCENARIOS = {
    "MNIST": MNIST,
    "EMNIST": EMNIST,
    "SVHN": SVHN,
    "CIFAR10": CIFAR10,
    "CIFAR100": CIFAR100,
    "TinyImageNet": TinyImageNet,
}