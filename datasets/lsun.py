from typing import Iterable
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, ConcatDataset
from torchvision.datasets import LSUNClass
from torchvision.transforms import *
from torchvision.datasets.utils import iterable_to_str, verify_str_arg
from core.data import IndexedBaseDataset, OneHot, ToInt
from tqdm import tqdm


class LSUNClassWithLabel(Dataset):
    def __init__(self, db, label):
        self.db = db
        self.label = label

    def __len__(self):
        return len(self.db)

    def __getitem__(self, index):
        x, _ = self.db[index]
        return x, self.label



class SmallLSUN(IndexedBaseDataset):
    def __init__(self, cache_folder:str, config:dict, pool_rng, encoded:bool):
        IndexedBaseDataset.__init__(self, cache_folder, config, pool_rng, encoded)
        self.x_shape = torch.Size([3, 224, 224])


    def _load_data(self):
        x_trans = Compose([
                Resize([224, 224]),
                ToTensor(),
            ])
        self.target_transform = OneHot(6)

        self.classes = self._verify_classes([
            "bridge_train", "church_outdoor_train", "conference_room_train",
            "dining_room_train", "restaurant_train", "tower_train",])

        # for each class, create an LSUNClassDataset
        num_points = 10000
        train_dbs = []
        val_dbs = []
        test_dbs = []
        for i, cls in enumerate(tqdm(self.classes)):
            db = LSUNClass(os.path.join(self.cache_folder, f"{cls}_lmdb"), transform=x_trans)
            assert len(db) > num_points + 300 + 1000
            idxs = np.arange(len(db))
            self.pool_rng.shuffle(idxs)
            train_idxs, val_idxs, test_idx = idxs[:num_points], idxs[num_points:num_points+300], idxs[num_points+300:num_points+300+1000]
            label = torch.zeros(len(self.classes))
            label[i] = 1.0
            train_dbs.append(LSUNClassWithLabel(Subset(db, train_idxs), label))
            val_dbs.append(LSUNClassWithLabel(Subset(db, val_idxs), label))
            test_dbs.append(LSUNClassWithLabel(Subset(db, test_idx), label))

        self.train_data = ConcatDataset(train_dbs)
        self.val_data = ConcatDataset(val_dbs)
        self.test_data = ConcatDataset(test_dbs)
        # compat
        self.train_data.classes = self.classes
        self.val_data.classes = self.classes
        self.test_data.classes = self.classes


    def _verify_classes(self, classes):
        categories = [
            "bedroom",
            "bridge",
            "church_outdoor",
            "classroom",
            "conference_room",
            "dining_room",
            "kitchen",
            "living_room",
            "restaurant",
            "tower",
        ]
        dset_opts = ["train", "val", "test"]

        try:
            verify_str_arg(classes, "classes", dset_opts)
            if classes == "test":
                classes = [classes]
            else:
                classes = [c + "_" + classes for c in categories]
        except ValueError:
            if not isinstance(classes, Iterable):
                msg = "Expected type str or Iterable for argument classes, but got type {}."
                raise ValueError(msg.format(type(classes)))

            classes = list(classes)
            msg_fmtstr_type = "Expected type str for elements in argument classes, but got type {}."
            for c in classes:
                verify_str_arg(c, custom_msg=msg_fmtstr_type.format(type(c)))
                c_short = c.split("_")
                category, dset_opt = "_".join(c_short[:-1]), c_short[-1]

                msg_fmtstr = "Unknown value '{}' for {}. Valid values are {{{}}}."
                msg = msg_fmtstr.format(category, "LSUN class", iterable_to_str(categories))
                verify_str_arg(category, valid_values=categories, custom_msg=msg)

                msg = msg_fmtstr.format(dset_opt, "postfix", iterable_to_str(dset_opts))
                verify_str_arg(dset_opt, valid_values=dset_opts, custom_msg=msg)

        return classes


    def __getitem__(self, index: int) :
        raise NotImplementedError
        """
        Args:
            index (int): Index

        Returns:
            tuple: Tuple (image, target) where target is the index of the target category.
        """
        target = 0
        sub = 0
        for ind in self.indices:
            if index < ind:
                break
            target += 1
            sub = ind

        db = self.dbs[target]
        index = index - sub

        if self.target_transform is not None:
            target = self.target_transform(target)

        img, _ = db[index]
        return img, target


    def __len__(self) -> int:
        raise NotImplementedError
        return self.length

    def extra_repr(self) -> str:
        return "Classes: {classes}".format(**self.__dict__)


    def load_pretext_data(self)->tuple[Dataset, Dataset]:
        x_trans = Compose([
            Resize([224, 224]),
        ])
        self.target_transform = OneHot(6)
        self.classes = self._verify_classes([
            "bridge_train", "church_outdoor_train", "conference_room_train",
            "dining_room_train", "restaurant_train", "tower_train", ])

        # for each class, create an LSUNClassDataset
        num_points = 10000
        train_dbs = []
        test_dbs = []
        for i, cls in enumerate(tqdm(self.classes)):
            db = LSUNClass(os.path.join(self.cache_folder, f"{cls}_lmdb"), transform=x_trans)
            assert len(db) > num_points + 1000
            idxs = np.arange(len(db))
            self.pool_rng.shuffle(idxs)
            train_idxs, test_idx = idxs[:num_points], idxs[num_points:num_points + 1000]
            label = torch.zeros(len(self.classes))
            label[i] = 1.0
            train_dbs.append(LSUNClassWithLabel(Subset(db, train_idxs), label))
            test_dbs.append(LSUNClassWithLabel(Subset(db, test_idx), label))

        return (ConcatDataset(train_dbs), ConcatDataset(test_dbs))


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



if __name__ == '__main__':
    import numpy as np
    import yaml
    with open(f"/home/thorben/phd/projects/low_data_cocktail/configs/lsun.yaml", 'r') as f:
        config = yaml.load(f, yaml.Loader)
    rng = np.random.default_rng(1234)
    ds = SmallLSUN("../datasets", config, rng, False)
    dl = DataLoader(ds.train_data, batch_size=None, num_workers=0)
    for x, y in dl:
        print(x.shape, y.shape)
