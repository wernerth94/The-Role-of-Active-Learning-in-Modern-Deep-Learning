from os.path import exists
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import EfficientNet

from core.data import IndexedBaseDataset
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from classifiers.seeded_layers import SeededLinear
from core.data_augmentation import NoAugmentation
from core.semi_supervised_learning import SSLMethod


class LinearModel(nn.Module):
    def __init__(self, model_rng, input_size:int, num_classes:int, dropout=None):
        super().__init__()
        self.dropout = dropout
        self.out = SeededLinear(model_rng, input_size, num_classes)

    def _encode(self, x:Tensor)->Tensor:
        return x

    def forward(self, x:Tensor)->Tensor:
        if self.dropout is not None:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.out(x)
        return x


class DenseModel(nn.Module):
    def __init__(self, model_rng, input_size:int, num_classes:int, hidden_sizes:tuple, dropout=None, add_head=True):
        assert len(hidden_sizes) > 0
        super().__init__()
        self.dropout = dropout

        self.inpt = SeededLinear(model_rng, input_size, hidden_sizes[0])
        self.hidden = nn.ModuleList()
        for i in range(len(hidden_sizes)):
            self.hidden.append(SeededLinear(model_rng, hidden_sizes[max(0, i - 1)], hidden_sizes[i]))
        if add_head:
            self.out = SeededLinear(model_rng, hidden_sizes[-1], num_classes)

    def _encode(self, x:Tensor)->Tensor:
        """
        The split bewteen encoding and prediction is important for agents that use latent features from the
        classifier like Coreset
        """
        if len(x.size()) == 4:
            # Pretext SimCLR workaround
            x = x.squeeze()
        x = self.inpt(x)
        x = F.relu(x)
        if self.dropout is not None:
            x = F.dropout(x, self.dropout, training=self.training)
        for h_layer in self.hidden:
            x = h_layer(x)
            x = F.relu(x)
            if self.dropout is not None:
                x = F.dropout(x, self.dropout, training=self.training)
        return x

    def forward(self, x:Tensor)->Tensor:
        x = self._encode(x)
        if hasattr(self, "out"):
            x = self.out(x)
        return x


class ConvolutionalModel(nn.Module):
    def __init__(self, input_size:Tuple[int], num_classes:int, hidden_sizes:Tuple[int]):
        assert len(hidden_sizes) > 0
        assert len(input_size) > 1 and len(input_size) < 4
        if len(input_size) == 2:
            print("found greyscale input. adding a color dimension for compatibility")
            input_size = (1, *input_size)
        super().__init__()

        self.inpt = nn.Conv2d(input_size[0], hidden_sizes[0], kernel_size=3)
        self.hidden = nn.ModuleList()
        for i in range(len(hidden_sizes)):
            self.hidden.append(nn.Conv2d(hidden_sizes[max(0, i - 1)], hidden_sizes[i], kernel_size=3))
        self.flatten = nn.Flatten()

        test_inpt = torch.zeros((1, *input_size))
        test_out = self._encode(test_inpt)

        self.out = nn.Linear(test_out.shape[-1], num_classes)

    def _encode(self, x:Tensor)->Tensor:
        """
        The split bewteen encoding and prediction is important for agents that use latent features from the
        classifier like Coreset
        """
        x = self.inpt(x)
        x = F.relu(x)
        for h_layer in self.hidden:
            x = h_layer(x)
            x = F.relu(x)
        x = self.flatten(x)
        return x

    def forward(self, x:Tensor)->Tensor:
        x = self._encode(x)
        x = self.out(x)
        return x


def construct_model(model_rng, dataset:IndexedBaseDataset, model_config:dict, add_head=True) -> Tuple[nn.Module, int]:
        '''
        Constructs the model by name and additional parameters
        Returns model and its output dim
        '''
        x_shape = dataset.x_shape
        img_size = dataset.x_shape[-2:]
        smallest_dim = min(img_size)
        n_classes = dataset.n_classes
        model_type = model_config["type"].lower()
        dropout = model_config["dropout"] if "dropout" in model_config else None
        # if model_type == "linear":
        #     return LinearModel(model_rng, x_shape[-1], n_classes, dropout), \
        #            n_classes
        if model_type == "resnet18":
            from classifiers.resnet import ResNet18
            enc_dim = 512
            img_size = dataset.x_shape[-2:]
            num_input_channels = dataset.x_shape[1]
            smallest_dim = min(img_size)
            model = ResNet18(model_rng=model_rng,
                            num_classes=n_classes, in_channels=x_shape[0],
                            dropout=dropout,
                            add_head=add_head)
            if smallest_dim >= 64:  # make it comparable to imagenet version of R18
                model.conv1 = torch.nn.Conv2d(num_input_channels, 64,
                                              kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        elif model_type == "resnet34":
            from classifiers.resnet import ResNet34
            enc_dim = 512
            img_size = dataset.x_shape[-2:]
            num_input_channels = dataset.x_shape[1]
            smallest_dim = min(img_size)
            model = ResNet34(model_rng=model_rng,
                            num_classes=n_classes, in_channels=x_shape[0],
                            dropout=dropout,
                            add_head=add_head)
            if smallest_dim >= 64:  # make it comparable to imagenet version of R34
                model.conv1 = torch.nn.Conv2d(num_input_channels, 64,
                                              kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        elif model_type == "resnet50":
            from classifiers.resnet import ResNet50
            enc_dim = 2048
            img_size = dataset.x_shape[-2:]
            num_input_channels = dataset.x_shape[1]
            smallest_dim = min(img_size)
            model = ResNet50(model_rng=model_rng,
                            num_classes=n_classes, in_channels=x_shape[0],
                            dropout=dropout,
                            add_head=add_head)
            if smallest_dim >= 64:  # make it comparable to imagenet version of R50
                model.conv1 = torch.nn.Conv2d(num_input_channels, 64,
                                              kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        elif model_type == "vit":
            from classifiers.vit import vit_b_8
            from torchvision.models.vision_transformer import vit_b_16
            enc_dim = 768
            if smallest_dim < 64:
                model = vit_b_8(image_size=smallest_dim, num_classes=n_classes)
            else:
                model = vit_b_16(image_size=smallest_dim, num_classes=n_classes)
        elif model_type == "convnext":
            from torchvision.models.convnext import convnext_tiny
            enc_dim = 768
            model = convnext_tiny(num_classes=n_classes)
            if not add_head:
                del model.classifier
                setattr(model, '_forward_impl', ForwardDummies.convnext_no_head.__get__(model))
        elif model_type == "efficientnet":
            from torchvision.models.efficientnet import efficientnet_v2_s
            enc_dim = 1280
            model = efficientnet_v2_s(num_classes=n_classes)
            if not add_head:
                del model.classifier
                setattr(model, '_forward_impl', ForwardDummies.efficientnet_v2_no_head.__get__(model))
            setattr(model, '_encode', ForwardDummies.efficientnet_v2_no_head.__get__(model))
            setattr(model, 'to', DeviceOverrides.to_override.__get__(model))
        elif model_type == "mlp":
            enc_dim = model_config["hidden"][-1]
            model = DenseModel(model_rng,
                              input_size=x_shape[-1],
                              num_classes=n_classes,
                              hidden_sizes=model_config["hidden"],
                              dropout=dropout,
                              add_head=add_head)
        else:
            raise NotImplementedError

        return model, enc_dim

def load_weights(model, config:dict):
    assert "encoder_checkpoint" in config["classifier"]
    assert exists(config["classifier"]["encoder_checkpoint"])
    model_name = config["classifier"]["type"].lower()
    if model_name == "resnet18":
        model.load_backbone(config["classifier"]["encoder_checkpoint"])
    elif model_name == "convnext":
        weights = torch.load(config["classifier"]["encoder_checkpoint"], weights_only=True, map_location='cpu')
        model.load_state_dict(weights, strict=False)
    elif model_name == "efficientnet":
        weights = torch.load(config["classifier"]["encoder_checkpoint"], weights_only=True, map_location='cpu')
        model.load_state_dict(weights, strict=False)
    else:
        raise ValueError(f"Unknown model: {model_name}")



def load_imagenet_weights(dataset:IndexedBaseDataset)->nn.Module:
    n_classes = dataset.n_classes
    img_size = dataset.x_shape[-2:]
    num_input_channels = dataset.x_shape[0]
    smallest_dim = min(img_size)
    model_config = dataset.config["classifier"]
    model_type = model_config["type"].lower()
    if model_type == "resnet18":
        from torchvision.models import resnet18
        resnet = resnet18()
        resnet.load_state_dict(torch.load("encoder_checkpoints/imagenet/resnet18.pth", weights_only=True))
        resnet.fc = nn.Linear(resnet.fc.in_features, dataset.n_classes)
        if smallest_dim < 64: # make it comparable to the other resnet
            resnet.conv1 = torch.nn.Conv2d(num_input_channels, 64,
                                        kernel_size=(3, 3), stride=1, padding=1, bias=False)
        # setattr(r18, "_encode", EncodeDummies._encode_R18)
        setattr(resnet, '_encode', EncodeDummies.resnet.__get__(resnet))
        return resnet
    elif model_type == "resnet34":
        from torchvision.models import resnet34
        resnet = resnet34()
        resnet.load_state_dict(torch.load("encoder_checkpoints/imagenet/resnet34.pth", weights_only=True))
        resnet.fc = nn.Linear(resnet.fc.in_features, dataset.n_classes)
        if smallest_dim < 64: # make it comparable to the other resnet
            resnet.conv1 = torch.nn.Conv2d(num_input_channels, 64,
                                        kernel_size=(3, 3), stride=1, padding=1, bias=False)
        setattr(resnet, '_encode', EncodeDummies.resnet.__get__(resnet))
        return resnet
    elif model_type == "resnet50":
        from torchvision.models import resnet50
        resnet = resnet50()
        resnet.load_state_dict(torch.load("encoder_checkpoints/imagenet/resnet50.pth", weights_only=True))
        resnet.fc = nn.Linear(resnet.fc.in_features, dataset.n_classes)
        if smallest_dim < 64: # make it comparable to the other resnet
            resnet.conv1 = torch.nn.Conv2d(num_input_channels, 64,
                                        kernel_size=(3, 3), stride=1, padding=1, bias=False)
        setattr(resnet, '_encode', EncodeDummies.resnet.__get__(resnet))
        return resnet
    elif model_type == "efficientnet":
        from torchvision.models.efficientnet import efficientnet_v2_s
        model = efficientnet_v2_s(num_classes=n_classes)
        model.load_state_dict(torch.load("encoder_checkpoints/imagenet/efficient_net_v2.pth.tar",
                                         weights_only=True), strict=False)
        setattr(model, '_encode', ForwardDummies.efficientnet_v2_no_head.__get__(model))
        setattr(model, 'to', DeviceOverrides.to_override.__get__(model))
        return model
    else:
        raise NotImplementedError


def fit_and_evaluate(dataset:IndexedBaseDataset,
                     model_rng,
                     da_methods:list,
                     max_epochs:int=4000,
                     patience:int=40,
                     da_prob:float=0.5,
                     ssl_method:SSLMethod=None,
                     pretrained:bool=False,
                     logger:SummaryWriter=None):
    from core.helper_functions import EarlyStopping
    loss = nn.CrossEntropyLoss()
    model = dataset.get_classifier(model_rng)
    if pretrained == "simclr":
        load_weights(model, dataset.config)
    elif pretrained == "imagenet":
        model = load_imagenet_weights(dataset)
        model.device = dataset.device
    elif pretrained != "none":
        raise ValueError(f"Pretraining method not recognized: {pretrained}")

    model = model.to(dataset.device)
    optimizer = dataset.get_optimizer(model)

    no_augment = NoAugmentation(dataset.config)

    if ssl_method:
        raise NotImplementedError
        ssl_model = ssl_method.get_ssl_model(model.backbone)
        ssl_optim = ssl_method.get_optimizer(ssl_model)
        train_dataloader = DataLoader(TensorDataset(dataset.train_data),
                                      batch_size=dataset.classifier_batch_size,
                                      shuffle=True, pin_memory=True)
        ssl_dataloader = DataLoader(TensorDataset(dataset.x_train,),
                                      batch_size=dataset.classifier_batch_size,
                                      shuffle=True, pin_memory=True)
    else:
        train_dataloader = DataLoader(dataset.train_data,
                                      batch_size=dataset.classifier_batch_size,
                                      shuffle=True, pin_memory=True)
    val_dataloader = DataLoader(dataset.val_data, batch_size=2*dataset.classifier_batch_size, pin_memory=True)
    test_dataloader = DataLoader(dataset.test_data, batch_size=2*dataset.classifier_batch_size, pin_memory=True)
    all_accs = []
    early_stop = EarlyStopping(patience=patience)
    # iterator = tqdm(range(max_epochs), disable=disable_progess_bar, miniters=1)
    for e in range(max_epochs):
        model.train()
        ssl_loss = 0.0
        train_loss = 0.0
        iterator = tqdm(train_dataloader)
        for batch_x, batch_y in iterator:
            batch_x = batch_x.to(dataset.device)
            batch_y = batch_y.to(dataset.device)
            coin = torch.rand(1).item()
            if len(da_methods) > 0 and coin < da_prob:
                augment_id = torch.randint(0, len(da_methods), (1,)).item()
                loss_value = da_methods[augment_id].train_batch(batch_x, batch_y, model, loss)
            else:
                loss_value = no_augment.train_batch(batch_x, batch_y, model, loss)
            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()
            if ssl_method is not None:
                ssl_loss += ssl_method.train_batch(ssl_dataloader, ssl_model, ssl_optim, 1)
            train_loss += loss_value.item()
        optimizer.zero_grad()
        logger.add_scalar("train_loss", train_loss, e)

        model.eval()
        with torch.no_grad():
            # measuring on test
            correct = 0.0
            test_loss = 0.0
            for batch_x, batch_y in test_dataloader:
                batch_x = batch_x.to(dataset.device)
                batch_y = batch_y.to(dataset.device)
                yHat = model(batch_x)
                predicted = torch.argmax(yHat, dim=1)
                correct += (predicted == torch.argmax(batch_y, dim=1)).sum().item()
                class_loss = loss(yHat, torch.argmax(batch_y.long(), dim=1))
                test_loss += class_loss.detach().cpu().numpy()
            test_acc = correct / len(dataset.test_data)
            all_accs.append(test_acc)
            logger.add_scalar("test_loss", test_loss, e)
            logger.add_scalar("test_acc", test_acc, e)
            iterator.set_postfix({"test loss": "%1.4f"%test_loss, "test acc": "%1.4f"%test_acc})

            # early stopping on validation
            loss_sum = 0.0
            for batch_x, batch_y in val_dataloader:
                batch_x = batch_x.to(dataset.device)
                batch_y = batch_y.to(dataset.device)
                yHat = model(batch_x)
                class_loss = loss(yHat, torch.argmax(batch_y.long(), dim=1))
                loss_sum += class_loss.detach().cpu().numpy()
            logger.add_scalar("validation_loss", loss_sum, e)
            logger.flush()
            if early_stop.check_stop(loss_sum):
                print(f"Early stop after {e} epochs")
                break
            logger.flush()
    return all_accs


class DeviceOverrides:
    def to_override(self, device):
        from torchvision.models.efficientnet import EfficientNet
        self.device = device
        return super(EfficientNet, self).to(device)


class ForwardDummies:
    def convnext_no_head(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return x

    def efficientnet_v2_no_head(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class EncodeDummies:
    def resnet(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        # out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        return out

    def vit_b(self, x):
        x = self._process_input(x)
        n = x.shape[0]
        # Expand the class token to the full batch
        batch_class_token = self.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.encoder(x)
        # Classifier "token" as used by standard language architectures
        return x[:, 0]



if __name__ == '__main__':
    import yaml
    import numpy as np
    from core.helper_functions import get_dataset_by_name
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = "splice"
    with open(f"configs/{dataset}.yaml", 'r') as f:
        config = yaml.load(f, yaml.Loader)
    DatasetClass = get_dataset_by_name(dataset)
    DatasetClass.inject_config(config)
    pool_rng = np.random.default_rng(1)
    dataset = DatasetClass("../datasets", config, pool_rng, encoded=0)
    dataset = dataset.to(device)
    model_rng = torch.Generator()
    model_rng.manual_seed(1)
    accs = fit_and_evaluate(dataset, model_rng)
    import matplotlib.pyplot as plt
    plt.plot(accs)

