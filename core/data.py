from abc import ABC, abstractmethod
from typing import Tuple, Literal, Union, Any, Optional
import os
from os.path import join, exists
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import Dataset, TensorDataset, DataLoader, Subset
import torchvision.transforms as transforms
from sklearn.preprocessing import MinMaxScaler

# class AugmentedDataset(TensorDataset):
#     def __init__(self, *tensors, transform=None):
#         assert len(tensors) == 2
#         super().__init__(*tensors)
#         self.transform = transform
#
#     def __getitem__(self, index):
#         x, y = super().__getitem__(index)
#         if self.transform is not None:
#             x = self.transform(x)
#         return (x, y)


class BaseDataset(ABC):

    def __init__(self,
                 cache_folder: str,
                 config: dict,
                 pool_rng: np.random.Generator,
                 encoded: bool,
                 data_file: str,
                 device=None,
                 load_instantly=True):

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        self.config = config
        self.encoded = encoded
        self.pool_rng = pool_rng
        self.data_file = data_file
        self.cache_folder = cache_folder
        if encoded:
            self.encoder_model_checkpoint = config["dataset_embedded"]["encoder_checkpoint"]
            data_config = config["dataset_embedded"]
        else:
            self.encoder_model_checkpoint = None
            data_config = config["dataset"]
        self.budget = data_config["budget"]
        self.initial_points_per_class = data_config["initial_points_per_class"]
        self.classifier_batch_size = data_config["classifier_batch_size"]
        self.class_fitting_mode = data_config["classifier_fitting_mode"]
        assert self.class_fitting_mode in ["from_scratch", "finetuning", "shrinking"], "Unkown fitting mode"

        self.name = str(self.__class__).split('.')[-1][:-2]
        if encoded:
            self.name += "Encoded"

        if load_instantly:
            self._load_or_download_data()  # Main call to load the data
            self.reset()  # resets the validation and seed set

            self.n_classes = self.y_test.shape[-1]
            self.x_shape = self.x_unlabeled.shape[1:]
            print(f"Loaded dataset: {self.name}")
            print(f"| Number of classes: {self.n_classes}")
            print(f"| Labeled Instances: {len(self.x_labeled)}")
            print(f"| Unlabeled Instances: {len(self.x_unlabeled)}")
            print(f"| Val Instances {len(self.x_val)}")
            print(f"| Test Instances {len(self.x_test)}")

    def reset(self):
        """
        Resets the validation split and creates a new one.
        Also chooses initial datapoints for the seed set
        """
        self._create_validation_split()
        self._create_seed_set()


    @classmethod
    def inject_config(cls, config:dict):
        """
        This method can be used to change the dataset config.
        I.e. add dropout to the classification model
        """
        pass

    @abstractmethod
    def _download_data(self, target_to_one_hot=True):
        """
        Downloads the data from web and saves it into self.cache_folder
        """
        pass

    @abstractmethod
    def load_pretext_data(self) -> tuple[Dataset, Dataset]:
        """
        Loads the raw data files for the pretext task (SimCLR)
        """
        pass

    @abstractmethod
    def get_pretext_transforms(self, config: dict) -> tuple[transforms.Compose, transforms.Compose]:
        """
        Loads the neccessary data transforms for the pretext task (SimCLR)
        """
        pass

    @abstractmethod
    def get_pretext_validation_transforms(self, config: dict) -> tuple[transforms.Compose, transforms.Compose]:
        """
        Loads the neccessary data transforms for the pretext task (SimCLR)
        """
        pass

    def _load_or_download_data(self):
        """
        Main loading function.
        Loads preprocessed data from disk or fetches it from the web
        """
        # make sure the base files are there
        if self.data_file is not None and \
           not exists(join(self.cache_folder, self.data_file)):
            print(f"No local copy of {self.name} found in {self.cache_folder}. \nDownloading Data...")
            self._download_data()
            assert hasattr(self, "x_train")
            assert hasattr(self, "y_train")
            assert hasattr(self, "x_test")
            assert hasattr(self, "y_test")
            self._save_data()

        # encode if neccessary
        if self.encoded and not exists(join(self.cache_folder, f"encoded_{self.data_file}")):
            print("Encoding the dataset...")
            x_train, y_train, x_test, y_test = self._load_data(encoded=False)
            self.n_classes = y_train.shape[-1]
            self.x_shape = x_train.shape[1:]
            self._encode(x_train, y_train, x_test, y_test)
            self._save_data()

        data = self._load_data(self.encoded)
        if data is None:
            raise ValueError(f"Dataset was not found in {self.cache_folder} and could not be downloaded")
        self.x_train, self.y_train, self.x_test, self.y_test = data
        return True

    def _encode(self, x_train, y_train, x_test, y_test):
        """
        Passes the data through the encoder model specified in the config
        """
        with torch.no_grad():
            device = "cpu"
            # device = "cuda" if torch.cuda.is_available() else "cpu"
            model = self.get_pretext_encoder(self.config)
            model.load_state_dict(torch.load(self.encoder_model_checkpoint, map_location=device))
            model = model.to(device)
            train_loader = DataLoader(TensorDataset(x_train.to(device)), shuffle=False, batch_size=512, drop_last=False)
            test_loader = DataLoader(TensorDataset(x_test.to(device)), shuffle=False, batch_size=512, drop_last=False)
            enc_train = torch.zeros((0, self.config["pretext_encoder"]["feature_dim"])).to(device)
            enc_test = torch.zeros((0, self.config["pretext_encoder"]["feature_dim"])).to(device)
            for x in tqdm(train_loader):
                x_enc = model(x[0])
                enc_train = torch.cat([enc_train, x_enc], dim=0)
            for x in tqdm(test_loader):
                x_enc = model(x[0])
                enc_test = torch.cat([enc_test, x_enc], dim=0)
            enc_train, enc_test = normalize(enc_train.numpy(), enc_test.numpy(), mode="mean_std")
            self.x_train, self.y_train, self.x_test, self.y_test = to_torch(enc_train, torch.float32, device), y_train, \
                                                                   to_torch(enc_test, torch.float32, device), y_test

    def _load_data(self, encoded) -> Union[None, Tuple]:
        """
        Loads the data from self.cache_folder
        Returns None on failure
        :return: None or tuple(x_train, y_train, x_test, y_test)
        """
        if encoded:
            file = os.path.join(self.cache_folder, f"encoded_{self.data_file}")
        else:
            file = os.path.join(self.cache_folder, self.data_file)
        if os.path.exists(file):
            dataset = torch.load(file, map_location=torch.device("cpu"), weights_only=True)
            return dataset["x_train"], dataset["y_train"], \
                   dataset["x_test"], dataset["y_test"]
        return None

    def get_classifier(self, model_rng) -> Module:
        """
        Constructs the classifier for this dataset according to the config
        :return: PyTorch Model
        """
        from classifiers.classifier import construct_model
        if self.encoded:
            model, enc_dim = construct_model(model_rng, self, self.config["classifier_embedded"])
        else:
            model, enc_dim = construct_model(model_rng, self, self.config["classifier"])
        self.config["ssl"]["enc_dim"] = enc_dim
        return model

    def get_pretext_encoder(self, seed=1, backbone=None, out_dim=None) -> nn.Module:
        """
        Constructs the encoding model for this dataset according to the config
        :return: PyTorch Model
        """
        from sim_clr.encoder import ContrastiveModel
        from classifiers.classifier import construct_model
        if backbone is None or out_dim is None:
            model_rng = torch.Generator()
            model_rng.manual_seed(seed)
            backbone, out_dim = construct_model(model_rng, self, self.config["pretext_encoder"], add_head=False)
        self.config["pretext_encoder"]["encoder_dim"] = out_dim
        model = ContrastiveModel({'backbone': backbone, 'dim': out_dim},
                                 head="mlp", features_dim=self.config["pretext_encoder"]["feature_dim"])
        return model

    def _construct_optimizer(self, model: Module, opt_config) -> Optimizer:
        opt_type = opt_config["type"].lower()
        if opt_type == "nadam":
            return torch.optim.NAdam(model.parameters(), lr=opt_config["lr"],
                                     weight_decay=opt_config["weight_decay"])
        if opt_type == "adamw":
            return torch.optim.AdamW(model.parameters(), lr=opt_config["lr"],
                                     weight_decay=opt_config["weight_decay"])
        if opt_type == "adam":
            return torch.optim.Adam(model.parameters(), lr=opt_config["lr"],
                                    weight_decay=opt_config["weight_decay"])
        if opt_type == "sgd":
            momentum = opt_config.get("momentum", 0.0)
            return torch.optim.SGD(model.parameters(), lr=opt_config["lr"],
                                   weight_decay=opt_config["weight_decay"],
                                   momentum=momentum)

    def get_optimizer(self, model: Module) -> Optimizer:
        """
        Constructs the optimizer for this dataset according to the config
        :return: PyTorch Optimizer
        """
        if self.encoded:
            return self._construct_optimizer(model, self.config["optimizer_embedded"])
        else:
            return self._construct_optimizer(model, self.config["optimizer"])

    def _save_data(self):
        if self.encoded:
            out_file = os.path.join(self.cache_folder, f"encoded_{self.data_file}")
        else:
            out_file = os.path.join(self.cache_folder, self.data_file)
        torch.save({
            "x_train": self.x_train,
            "y_train": self.y_train,
            "x_test": self.x_test,
            "y_test": self.y_test,
        }, out_file)
        return True

    def _create_seed_set(self):
        """
        Selects n samples per class and add them to the labeled set.
        n = config["dataset"]["initial_points_per_class"]
        """
        n_classes = self.y_train.shape[1]
        x_labeled, y_labeled = [], []

        ids = np.arange(self.x_train.shape[0], dtype=int)
        self.pool_rng.shuffle(ids)
        # np.random.shuffle(ids)
        per_class_intances = [0 for _ in range(n_classes)]
        used_ids = []
        for i in ids:
            label = torch.argmax(self.y_train[i])
            if per_class_intances[label] < self.initial_points_per_class:
                x_labeled.append(i)
                y_labeled.append(i)
                used_ids.append(i)
                per_class_intances[label] += 1
            if sum(per_class_intances) >= self.initial_points_per_class * n_classes:
                break
        unusedIds = [i for i in np.arange(self.x_train.shape[0]) if i not in used_ids]
        self.x_labeled = self.x_train[x_labeled]
        self.y_labeled = self.y_train[y_labeled]
        self.x_unlabeled = self.x_train[unusedIds]
        self.y_unlabeled = self.y_train[unusedIds]
        return True


    def _create_validation_split(self):
        if hasattr(self, "x_val"):
            # concat previous validation split and re-split
            self.x_train = torch.cat([self.x_train, self.x_val], dim=0)
            self.y_train = torch.cat([self.y_train, self.y_val], dim=0)

        ids = np.arange(self.x_train.shape[0], dtype=int)
        self.pool_rng.shuffle(ids)
        cut = int(len(ids) * self.config["dataset"]["validation_split"])
        train_ids = ids[cut:]
        val_ids = ids[:cut]
        self.x_val = self.x_train[val_ids]
        self.y_val = self.y_train[val_ids]
        self.x_train = self.x_train[train_ids]
        self.y_train = self.y_train[train_ids]


    def _convert_data_to_tensors(self):
        self.x_train = to_torch(self.x_train, torch.uint8, device=self.device)
        self.y_train = to_torch(self.y_train, torch.uint8, device=self.device)
        self.x_test = to_torch(self.x_test, torch.uint8, device=self.device)
        self.y_test = to_torch(self.y_test, torch.uint8, device=self.device)

    def to(self, device):
        """
        This mirrors the behavior of tensor.to(device), but without copying the data
        :param device: cuda or cpu
        :return: self
        """
        self.device = device
        for attr in dir(self):
            if not attr.startswith('__'):
                value = getattr(self, attr)
                if type(value) == torch.Tensor:
                    setattr(self, attr, value.to(device))
        return self

    def get_meta_data(self) -> str:
        return f"{self.name}\n" \
               f"Budget: {self.budget}\n" \
               f"Seeding points per class: {self.initial_points_per_class}\n" \
               f"Classifier Batch Size: {self.classifier_batch_size}"


# class IndexedDataset(Dataset):
#     indices: torch.Tensor
#     base_dataset: torch.utils.data.Dataset
#
#     def __init__(self, base_dataset, indices):
#         self.base_dataset = base_dataset
#         self.indices = indices
#
#     def __getitem__(self, index):
#         return self.base_dataset[self.indices[index]]
#
#     def __len__(self):
#         return len(self.indices)
#
#     def to(self, device):
#         self.base_dataset = self.base_dataset.to(device)
#         return self



class IndexedBaseDataset(BaseDataset):
    def __init__(self,
                 cache_folder: str,
                 config: dict,
                 pool_rng: np.random.Generator,
                 encoded: bool,
                 device=None):

        super().__init__(cache_folder, config, pool_rng, encoded, None, device,
                         load_instantly=False)

        self._load_or_download_data()  # Main call to load the data
        self.reset()  # resets the validation and seed set

        if isinstance(self.train_data, Subset):
            self.n_classes = len(self.train_data.dataset.classes)
        else:
            self.n_classes = len(self.train_data.classes)
        print(f"Loaded dataset: {self.name}")
        print(f"| Number of classes: {self.n_classes}")
        print(f"| Labeled Instances: {len(self.labeled_data)}")
        print(f"| Unlabeled Instances: {len(self.unlabeled_data)}")
        print(f"| Val Instances {len(self.val_data)}")
        print(f"| Test Instances {len(self.test_data)}")

    train_data: Dataset
    val_data: Dataset
    test_data: Dataset

    def _load_or_download_data(self):
        """
        Main loading function.
        Loads preprocessed data from disk or fetches it from the web
        """

        # encode if necessary
        if self.encoded and not exists(join(self.cache_folder, f"encoded_{self.data_file}")):
            raise NotImplementedError("TODO")
            print("Encoding the dataset...")
            x_train, y_train, x_test, y_test = self._load_data(encoded=False)
            self.n_classes = y_train.shape[-1]
            self.x_shape = x_train.shape[1:]
            self._encode(x_train, y_train, x_test, y_test)
            self._save_data()

        self._load_data()
        return True


    def _create_seed_set(self):
        """
        Selects n samples per class and add them to the labeled set.
        n = config["dataset"]["initial_points_per_class"]
        """
        if isinstance(self.train_data, Subset):
            n_classes = len(self.train_data.dataset.classes)
        else:
            n_classes = len(self.train_data.classes)
        labeled_ids = []

        ids = np.arange(len(self.train_data), dtype=int)
        self.pool_rng.shuffle(ids)
        per_class_intances = [0 for _ in range(n_classes)]
        success = False
        for i in ids:
            label = torch.argmax(self.train_data[i][1])
            if per_class_intances[label] < self.initial_points_per_class:
                labeled_ids.append(i)
                per_class_intances[label] += 1
            if sum(per_class_intances) >= self.initial_points_per_class * n_classes:
                success = True
                break
        if not success:
            raise ValueError("Not enough points for each class found")
        unused_ids = [i for i in np.arange(len(self.train_data)) if i not in labeled_ids]
        self.labeled_data = torch.tensor(labeled_ids)
        self.unlabeled_data = torch.tensor(unused_ids)
        return success


    def _create_validation_split(self):
        if hasattr(self, "val_data"):
            pass # do nothing
        else:
            raise ValueError("No Validation split found")


    def _download_data(self, target_to_one_hot=True):
        pass

    @abstractmethod
    def load_pretext_data(self) -> tuple[Dataset, Dataset]:
        """
        Loads the raw data files for the pretext task (SimCLR)
        """
        pass

    @abstractmethod
    def get_pretext_transforms(self, config: dict) -> transforms.Compose:
        """
        Loads the necessary data transforms for the pretext task (SimCLR)
        """
        pass

    @abstractmethod
    def get_pretext_validation_transforms(self, config: dict) -> transforms.Compose:
        """
        Loads the necessary data transforms for the pretext task (SimCLR)
        """
        pass



class PseudoLabelDataset(Dataset):
    def __init__(self, x:torch.utils.data.Subset, y:torch.Tensor):
        self.x = x
        self.y = y

    def __getitem__(self, index):
        return self.x[index][0], self.y[index]

    def __len__(self):
        return len(self.x)


class VectorDataset(Dataset[Tuple[torch.Tensor, ...]]):
    '''
    Extension of the torch BaseDataset
    Used for pretext training
    '''
    arrays: Tuple[np.ndarray, ...]

    def __init__(self, *arrays: Union[np.ndarray, torch.Tensor]) -> None:
        # assert all(arrays[0].shape[0] == tensor.shape[0] for tensor in arrays), "Size mismatch between tensors"
        self.arrays = arrays

    def __getitem__(self, index):
        return tuple(array[index] for array in self.arrays)

    def __len__(self):
        return self.arrays[0].shape[0]


##################################################################
# Data loading functions, etc.

def to_torch(x: Any, dtype: Optional[torch.dtype] = None,
             device: Union[str, int, torch.device] = "cpu", ) -> torch.Tensor:
    """
    Convert an object to torch.Tensor
    Ref: Tianshou
    """
    if isinstance(x, np.ndarray) and issubclass(
            x.dtype.type, (np.bool_, np.number)
    ):  # most often case
        x = torch.from_numpy(x).to(device)
        if dtype is not None:
            x = x.type(dtype)
        return x
    elif isinstance(x, torch.Tensor):  # second often case
        if dtype is not None:
            x = x.type(dtype)
        return x.to(device)
    else:  # fallback
        raise TypeError(f"object {x} cannot be converted to torch.")


def normalize(x_train, x_test, mode: Literal["none", "mean", "mean_std", "min_max"] = "min_max"):
    if mode == "mean":
        x_train = (x_train - np.mean(x_train, axis=0))
        x_test = (x_test - np.mean(x_test, axis=0))
    elif mode == "mean_std":
        std_train, std_test = np.std(x_train, axis=0), np.std(x_test, axis=0)
        std_train[std_train == 0.0] = 1.0  # replace 0 to avoid division by 0
        std_test[std_test == 0.0] = 1.0
        x_train = (x_train - np.mean(x_train, axis=0)) / std_train
        x_test = (x_test - np.mean(x_test, axis=0)) / std_test
    elif mode == "min_max":
        scaler = MinMaxScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.fit_transform(x_test)
        x_train, x_test = np.nan_to_num(x_train), np.nan_to_num(x_test)
    else:
        raise ValueError(f"Normalization not known: {mode}")
    return x_train, x_test


def subsample_data(x, y, fraction: float, pool_rng: np.random.Generator):
    all_ids = np.arange(len(x))
    pool_rng.shuffle(all_ids)
    cutoff = int(len(all_ids) * fraction)
    ids = all_ids[:cutoff]
    new_x = x[ids]
    new_y = y[ids]
    return new_x, new_y


def convert_to_channel_first(train: Union[Tensor, np.ndarray], test: Union[Tensor, np.ndarray]):
    if isinstance(train, np.ndarray):
        train = np.moveaxis(train, -1, 1)
        test = np.moveaxis(test, -1, 1)
    else:
        train = train.permute(0, 3, 1, 2)
        test = test.permute(0, 3, 1, 2)
    return train, test


def to_one_hot(labels:np.ndarray)->np.ndarray:
    one_hot = np.zeros((len(labels), labels.max() + 1))
    one_hot[np.arange(len(labels)), labels] = 1
    return one_hot

def postprocess_torch_dataset(train, test) -> Tuple:
    x_train, y_train = train.data, np.array(train.targets)
    x_test, y_test = test.data, np.array(test.targets)
    one_hot_train = np.zeros((len(y_train), y_train.max() + 1))
    one_hot_train[np.arange(len(y_train)), y_train] = 1
    one_hot_test = np.zeros((len(y_test), y_test.max() + 1))
    one_hot_test[np.arange(len(y_test)), y_test] = 1
    return x_train, one_hot_train, x_test, one_hot_test


def postprocess_svm_data(train: tuple, test: tuple, target_to_one_hot=True) -> Tuple:
    # convert labels to int
    x_train, y_train = train[0], train[1].astype(int)
    x_test, y_test = test[0], test[1].astype(int)
    # convert inputs to numpy arrays
    x_train = x_train.toarray()
    x_test = x_test.toarray()
    # convert svm labels to onehot
    if -1 in y_train:
        # binary case
        mask = y_train == -1
        y_train[mask] += 1
        mask = y_test == -1
        y_test[mask] += 1
    elif 0 not in y_train:
        # multi label, but starts at 1
        assert len(np.unique(y_train)) == y_train.max()  # sanity check
        y_train = y_train - 1
        y_test = y_test - 1
    if target_to_one_hot:
        one_hot_train = np.zeros((len(y_train), y_train.max() + 1))
        one_hot_train[np.arange(len(y_train)), y_train] = 1
        one_hot_test = np.zeros((len(y_test), y_test.max() + 1))
        one_hot_test[np.arange(len(y_test)), y_test] = 1
        return x_train, one_hot_train, x_test, one_hot_test
    return x_train, y_train, x_test, y_test


def load_numpy_dataset(file_name: str) -> Union[None, Tuple]:
    if os.path.exists(file_name):
        try:
            with np.load(os.path.join(file_name, file_name), allow_pickle=True) as f:
                x_train, y_train = f['x_train'], f['y_train']
                x_test, y_test = f['x_test'], f['y_test']
            return x_train, y_train, x_test, y_test
        except:
            pass
    return None


class ToInt(torch.nn.Module):
    def forward(self, x:torch.Tensor):
        return x.type(torch.int64)


class OneHot(torch.nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.n_classes = n_classes

    def forward(self, x:torch.Tensor):
        return torch.nn.functional.one_hot(torch.tensor(x), num_classes=self.n_classes).float()


class ChannelFirst(torch.nn.Module):
    def forward(self, x:torch.Tensor):
        return torch.moveaxis(x, -1, 1)


class GaussianNoise(Module):
    '''
    Custom transform for augmenting vector datasets
    '''

    def __init__(self, scale=0.1, seed=1):
        super().__init__()
        self.scale = scale
        self.rng = np.random.default_rng(seed)

    def forward(self, x: Tensor):
        return x + (self.rng.normal(0, self.scale, size=x.size())).astype(np.float32)


class VectorToTensor(Module):
    """
    Custom data Transform used for compatibility in the pretext tasks
    """
    def forward(self, x: Union[list, np.ndarray]):
        return torch.Tensor(x).type(torch.float32)
