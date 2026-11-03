import torch
from torch.nn import Module
from torchvision import transforms
from torch import Tensor
from abc import abstractmethod
import matplotlib.pyplot as plt

class Identity(torch.nn.Module):
    def forward(self, x):
        return x

class DataAugmentation:
    def __init__(self, config):
        self.image_size = (int(config["dataset"]["image_height"]), int(config["dataset"]["image_width"]))
        # self.normalize = transforms.Compose([
        #     transforms.Normalize((0.485, 0.456, 0.406),
        #                            (0.229, 0.224, 0.225)),  # Normalize with ImageNet stats
        # ])
        self.normalize = Identity()

    @abstractmethod
    def apply(self, x:Tensor, y:Tensor):
        raise NotImplementedError

    @abstractmethod
    def train_batch(self, x:Tensor, y:Tensor, model:Module, criterion):
        raise NotImplementedError


class SimpleDataAugmentation(DataAugmentation):

    def apply(self, x:Tensor, y:Tensor):
        return self.normalize(self.transform(x)), y

    def train_batch(self, x:Tensor, y:Tensor, model:Module, criterion):
        x, _ = self.apply(x, None)
        x = self.normalize(x)
        y_hat = model(x)
        loss_value = criterion(y_hat, y)
        return loss_value


class DAMixup(DataAugmentation):

    def __init__(self, config, alpha=1.0):
        from torch.distributions import Beta
        super().__init__(config)
        self.beta = Beta(alpha, alpha)


    def apply(self, x:Tensor, y:Tensor):
        lambda_ = self.beta.sample((len(x), 1, 1, 1)).to(x.device)
        index = torch.randperm(x.size(0))
        mixed_x = lambda_ * x + (1 - lambda_) * x[index, :]
        lambda_ = lambda_.squeeze(-1).squeeze(-1)
        mixed_y = lambda_ * y + (1 - lambda_) * y[index]
        return mixed_x, mixed_y, lambda_


    def train_batch(self, x:Tensor, y:Tensor, model:Module, criterion):
        mixed_x, mixed_y, lambda_ = self.apply(x, y)
        mixed_x = self.normalize(mixed_x)
        y_hat = model(mixed_x)
        lambda_ = lambda_.squeeze()
        criterion.reduction = "none"
        loss_value = lambda_ * criterion(y_hat, y) + (1 - lambda_) * criterion(y_hat, mixed_y)
        criterion.reduction = "mean"
        return loss_value.mean()



class DAAutoAugment(DataAugmentation):

    class ToUint(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return (x * 255).to(torch.uint8)

    class ToFloat(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return x.to(torch.float) / 255.0

    def __init__(self, config):
        super().__init__(config)
        from torchvision.transforms import AutoAugment, AutoAugmentPolicy
        dataset = config["current_run_info"]["dataset"]
        if dataset == "cifar10" or dataset == "cifar100":
            policy = AutoAugmentPolicy.CIFAR10
        else:
            policy = AutoAugmentPolicy.IMAGENET
        self.transform = AutoAugment(policy=policy)
        self.pre_transform = transforms.Compose([ self.ToUint() ])
        self.post_transform = transforms.Compose([ self.ToFloat() ])


    def apply(self, x:Tensor, y:Tensor):
        x = self.pre_transform(x)
        x = self.transform(x)
        x = self.post_transform(x)
        return self.normalize(x)


    def train_batch(self, x:Tensor, y:Tensor, model:Module, criterion):
        x = self.apply(x, y)
        y_hat = model(x)
        loss_value = criterion(y_hat, y)
        return loss_value


class DARotate(SimpleDataAugmentation):
    def __init__(self, config):
        super().__init__(config)
        from torchvision.transforms import RandomRotation
        self.transform = RandomRotation(degrees=20.0)


class DACrop(SimpleDataAugmentation):
    def __init__(self, config):
        super().__init__(config)
        from torchvision.transforms.v2 import RandomResizedCrop
        self.transform = RandomResizedCrop(size=self.image_size, scale=(0.8, 1.0), ratio=(0.8, 1.2))


class NoAugmentation(DataAugmentation):
    def __init__(self):
        pass

    def apply(self, x:Tensor, y:Tensor):
        return x, y

    def train_batch(self, x:Tensor, y:Tensor, model:Module, criterion):
        y_hat = model(x)
        loss_value = criterion(y_hat, y)
        return loss_value
