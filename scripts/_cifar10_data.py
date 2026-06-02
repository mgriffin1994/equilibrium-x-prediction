"""Shared CIFAR-10 LightningDataModule for all EqM training scripts."""
import lightning as L
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader


class CIFAR10DataModule(L.LightningDataModule):
    def __init__(self, batch_size=128, data_dir="data/", num_workers=4):
        super().__init__()
        self.batch_size = batch_size
        self.data_dir = data_dir
        self.num_workers = num_workers

    def setup(self, stage=None):
        transform = T.Compose([
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self.train_ds = torchvision.datasets.CIFAR10(
            root=self.data_dir, train=True, download=True, transform=transform
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )
