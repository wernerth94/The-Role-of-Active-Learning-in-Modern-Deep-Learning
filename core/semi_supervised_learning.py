from abc import abstractmethod

from sim_clr.encoder import ContrastiveModel
from sim_clr.loss import SimCLRLoss
from torch.optim import SGD
from torchvision.transforms import *
import math
import torch

class SSLMethod:
    @abstractmethod
    def get_ssl_model(self, backbone):
        raise NotImplementedError

    @abstractmethod
    def get_optimizer(self, model):
        raise NotImplementedError

    @abstractmethod
    def train_batch(self, dataloader, model, optimizer, num_batches):
        raise NotImplementedError



class SSLSimCLR(SSLMethod):

    def __init__(self, config, starting_lr=0.01):
        self.config = config
        self.starting_lr = starting_lr
        self.lr = starting_lr
        self.criterion = SimCLRLoss(config["ssl"]["clr_temperature"])
        self.transform = Compose([
                RandomResizedCrop(size=32),
                RandomHorizontalFlip(),
                RandomApply([
                    ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4,
                                           hue=0.1)
                ], p=0.8),
                RandomGrayscale(p=0.2),
                # ToTensor(),
                # Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
            ])


    def get_ssl_model(self, backbone):
        model = ContrastiveModel({'backbone': backbone, 'dim': self.config["ssl"]["enc_dim"]},
                         head="mlp", features_dim=self.config["ssl"]["feature_dim"])
        return model


    def get_optimizer(self, model):
        return SGD(model.parameters(),
                   lr=self.starting_lr,
                   nesterov=False,
                   weight_decay=0.0001,
                   momentum=0.9)


    def train_batch(self, dataloader, model, optimizer, num_batches):
        # assert num_batches <= len(dataloader)
        loss_sum = 0.0
        iterator = iter(dataloader)
        for _ in range(num_batches):
            x = next(iterator)[0]
            with torch.no_grad():
                b, c, h, w = x.size()
                x_aug = self.transform(x.clone())
                input_ = torch.cat([x.unsqueeze(1), x_aug.unsqueeze(1)], dim=1)
                input_ = input_.view(-1, c, h, w)

            output = model(input_).view(x.size(0), 2, -1)
            loss = self.criterion(output)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        return loss_sum


    def adjust_learning_rate(self, config, optimizer, epoch):
        raise NotImplementedError
        # TODO Max epochs doesnt make sense here
        def cosine(lr, decay=0.1, max_epochs=500):
            eta_min = lr * (decay ** 3)
            return eta_min + (lr - eta_min) * (1 + math.cos(math.pi * epoch / max_epochs)) / 2

        if config["pretext_optimizer"]["lr_scheduler"] == "cosine":
            lr = cosine(config["pretext_optimizer"]["lr"],
                        config["pretext_optimizer"]["lr_scheduler_decay"],
                        config["pretext_training"]["epochs"])
        else:
            raise NotImplementedError

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        return lr
