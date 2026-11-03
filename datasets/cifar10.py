import torch
import numpy as np
from torch.utils.data import Dataset, Subset
import torchvision
from torchvision import transforms
from core.data import IndexedBaseDataset, OneHot, ChannelFirst, ToInt

class Cifar10(IndexedBaseDataset):
    def __init__(self, cache_folder:str, config:dict, pool_rng, encoded:bool):
        super().__init__(cache_folder, config, pool_rng, encoded)
        self.x_shape = torch.Size([3, 32, 32])


    def _load_data(self, target_to_one_hot=True):
        trans = transforms.Compose([transforms.ToTensor(),
                                    ChannelFirst()])
        target_transform = OneHot(10) if target_to_one_hot else None
        train = torchvision.datasets.CIFAR10(root=self.cache_folder, train=True, download=True,
                                             transform=trans, target_transform=target_transform)
        test = torchvision.datasets.CIFAR10(root=self.cache_folder, train=False, download=True,
                                            transform=trans, target_transform=target_transform)

        ids = np.arange(len(train))
        self.pool_rng.shuffle(ids)  # dynamic validation set
        cut = int(len(ids) * self.config["dataset"]["validation_split"])
        train_ids, val_ids = ids[cut:], ids[:cut]
        self.train_data = Subset(train, train_ids)
        self.val_data = Subset(train, val_ids)
        self.test_data = test
        print("Download successful")


    def load_pretext_data(self)->tuple[Dataset, Dataset]:
        target_transform = OneHot(10)
        train = torchvision.datasets.CIFAR10(root=self.cache_folder, train=True, download=True,
                                             target_transform=target_transform)
        ids = np.arange(len(train))
        self.pool_rng.shuffle(ids)  # dynamic validation set
        cut = int(len(ids) * self.config["dataset"]["validation_split"])
        train_ids, val_ids = ids[cut:], ids[:cut]
        return (Subset(train, train_ids), Subset(train, val_ids))


    def get_pretext_transforms(self, config:dict, img_to_tensor=True)->tuple[transforms.Compose, transforms.Compose]:
        x_trans = transforms.Compose([
                transforms.RandomResizedCrop(size=32),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([
                    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4,
                                           hue=0.1)
                ], p=0.8),
                transforms.RandomGrayscale(p=0.2)
            ])
        if img_to_tensor:
            x_trans = transforms.Compose([
                x_trans,
                transforms.ToTensor(),
                ChannelFirst(),
                transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
            ])
        y_trans = transforms.Compose([ToInt()])
        return (x_trans, y_trans)

    def get_pretext_validation_transforms(self, config:dict)->tuple[transforms.Compose, transforms.Compose]:
        x_trans = transforms.Compose([
                transforms.CenterCrop(32),
                transforms.ToTensor(),
                ChannelFirst(),
                transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
            ])
        y_trans = transforms.Compose([ToInt()])
        return (x_trans, y_trans)

    def get_meta_data(self) ->str:
        s = super().get_meta_data() + '\n'
        s += "Source: TorchVision\n" \
             "Normalization: Linear between [-1..1]\n" \
             "Classifier: ResNet18"
        return s

