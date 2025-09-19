from os.path import split
import torch
from torch.utils.data import Dataset
import torchvision
from torchvision import transforms
from core.data import IndexedBaseDataset, OneHot

class Imagenette(IndexedBaseDataset):
    def __init__(self, cache_folder:str, config:dict, pool_rng, encoded:bool):
        super().__init__(cache_folder, config, pool_rng, encoded)
        self.x_shape = torch.Size([3, 224, 224])


    def _load_data(self, target_to_one_hot=True):
        transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Resize images to 224x224
            transforms.ToTensor(),  # Convert images to PyTorch tensors
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # Normalize with ImageNet stats
        ])
        target_transform = OneHot(257) if target_to_one_hot else None
        self.train_data = torchvision.datasets.Imagenette(root=self.cache_folder, split="train",
                                                          transform=transform, target_transform=target_transform)
        self.val_data = torchvision.datasets.Imagenette(root=self.cache_folder, split="val",
                                                        transform=transform, target_transform=target_transform)
        self.test_data = torchvision.datasets.Imagenette(root=self.cache_folder, split="test",
                                                         transform=transform, target_transform=target_transform)
        # x_test, self.y_test = subsample_data(x_test, y_test, test_data_fraction, self.pool_rng)


    def load_pretext_data(self)->tuple[Dataset, Dataset]:
        raise NotImplementedError
        # train_dataset = torchvision.datasets.CIFAR10(root=self.cache_folder, train=True, download=True)
        # val_dataset = torchvision.datasets.CIFAR10(root=self.cache_folder, train=False, download=True)
        # train_dataset.targets = torch.Tensor(train_dataset.targets).int()
        # val_dataset.targets = torch.Tensor(val_dataset.targets).int()
        # return (train_dataset, val_dataset)

    def get_pretext_transforms(self, config:dict)->transforms.Compose:
        raise NotImplementedError
        # return transforms.Compose([
        #         transforms.RandomResizedCrop(size=32),
        #         transforms.RandomHorizontalFlip(),
        #         transforms.RandomApply([
        #             transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4,
        #                                    hue=0.1)
        #         ], p=0.8),
        #         transforms.RandomGrayscale(p=0.2),
        #         transforms.ToTensor(),
        #         transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        #     ])

    def get_pretext_validation_transforms(self, config:dict)->transforms.Compose:
        raise NotImplementedError
        # return transforms.Compose([
        #         transforms.CenterCrop(32),
        #         transforms.ToTensor(),
        #         transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        #     ])

    def get_meta_data(self) ->str:
        raise NotImplementedError
        # s = super().get_meta_data() + '\n'
        # s += "Source: TorchVision\n" \
        #      "Normalization: Linear between [-1..1]\n" \
        #      "Classifier: ResNet18"
        # return s

