from os.path import split

import torch
from torch.utils.data import Dataset, Subset
import torchvision
from torchvision import transforms
from core.data import IndexedBaseDataset, OneHot, ToInt
import numpy as np
from PIL import Image

class ThreeColorChannels(torch.nn.Module):

    def forward(self, x):
        if isinstance(x, Image.Image) and x.mode != "RGB":
            return x.convert("RGB")
        elif isinstance(x, torch.Tensor) and x.shape[0] == 1:
            return torch.cat([x, x, x], dim=0)
        else:
            return x



class Caltech256(IndexedBaseDataset):
    def __init__(self, cache_folder:str, config:dict, pool_rng, encoded:bool):
        super().__init__(cache_folder, config, pool_rng, encoded)
        self.x_shape = torch.Size([3, 224, 224])


    def _load_data(self, target_to_one_hot=True):
        transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Resize images to 224x224
            ThreeColorChannels(),
            transforms.ToTensor(),
        ])
        target_transform = OneHot(257) if target_to_one_hot else None
        data = torchvision.datasets.Caltech256(root=self.cache_folder, transform=transform, target_transform=target_transform,
                                               download=True)
        data.classes = data.categories # compat

        ids = np.arange(len(data))
        gen = np.random.default_rng(42)  # static test set
        gen.shuffle(ids)
        cut = int(len(ids)*0.8)
        train_ids, test_ids = ids[:cut], ids[cut:]
        self.pool_rng.shuffle(train_ids)  # dynamic validation set
        cut = int(len(train_ids) * self.config["dataset"]["validation_split"])
        val_ids = train_ids[:cut]
        train_ids = train_ids[cut:]

        self.train_data = Subset(data, train_ids)
        self.val_data = Subset(data, val_ids)
        self.test_data = Subset(data, test_ids)


    def load_pretext_data(self)->tuple[Dataset, Dataset]:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Resize images to 224x224
            ThreeColorChannels(),
        ])
        target_transform = OneHot(257)
        data = torchvision.datasets.Caltech256(root=self.cache_folder, transform=transform,
                                               target_transform=target_transform,
                                               download=True)
        ids = np.arange(len(data))
        gen = np.random.default_rng(42)  # static test set
        gen.shuffle(ids)
        cut = int(len(ids) * 0.8)
        train_ids, _ = ids[:cut], ids[cut:] # split of test data
        self.pool_rng.shuffle(train_ids)  # dynamic validation set
        cut = int(len(train_ids) * 0.8)
        val_ids = train_ids[:cut]
        train_ids = train_ids[cut:]
        return (Subset(data, train_ids), Subset(data, val_ids))


    def get_pretext_transforms(self, config: dict) -> tuple[transforms.Compose, transforms.Compose]:
        x_trans = transforms.Compose([
            transforms.RandomResizedCrop(size=224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4,
                                       hue=0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        ])
        y_trans = transforms.Compose([ToInt()])
        return (x_trans, y_trans)


    def get_pretext_validation_transforms(self, config: dict) -> tuple[transforms.Compose, transforms.Compose]:
        x_trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        ])
        y_trans = transforms.Compose([ToInt()])
        return (x_trans, y_trans)


    def get_meta_data(self) ->str:
        s = super().get_meta_data() + '\n'
        s += "Source: TorchVision\n" \
             "Normalization: Imagenet means\n" \
             "Classifier: ResNet18"
        return s

