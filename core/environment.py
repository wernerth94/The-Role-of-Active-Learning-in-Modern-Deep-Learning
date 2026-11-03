import math

import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, ConcatDataset
import torch.nn.functional as F
import gym
from torch.utils.tensorboard import SummaryWriter
from core.data import IndexedBaseDataset, PseudoLabelDataset
from core.helper_functions import EarlyStopping, get_dataset_instance_from_subset
from core.semi_supervised_learning import SSLMethod
from core.model_training import *
from sim_clr.data import AugmentedDataset, collate_custom


class ALGame(gym.Env):

    def __init__(self, dataset: IndexedBaseDataset,
                 da_methods: list,
                 pool_rng: np.random.Generator,
                 model_seed: int,
                 data_loader_seed: int = 2023,
                 da_prob = 0.5,
                 semi_supervised:SSLMethod = None,
                 pretraining:str = "",
                 pseudo_label_perc:float = 0.0,
                 train_jointly = False,
                 debug_logger:SummaryWriter = None,
                 device = None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        self.debug_logger = debug_logger
        self.pool_rng = pool_rng
        self.data_loader_seed = data_loader_seed
        self.model_rng = torch.Generator()
        self.model_rng.manual_seed(model_seed)
        self.data_loader_rng = torch.Generator()
        self.data_loader_rng.manual_seed(self.data_loader_seed)
        self.da_methods = da_methods
        self.da_prob = da_prob
        self.no_augment = NoAugmentation()
        self.semi_supervised = semi_supervised
        self.pretraining = pretraining
        self.pseudo_label_perc = pseudo_label_perc
        self.joint_training = train_jointly
        if self.semi_supervised is not None:
            self.ssl_dataloader = DataLoader(dataset.train_data,
                                            batch_size=dataset.classifier_batch_size,
                                            shuffle=True)
        self.dataset = dataset
        self.budget = dataset.budget
        self.fitting_mode = dataset.class_fitting_mode
        self.loss = nn.CrossEntropyLoss().to(self.device)
        self.current_test_accuracy = 0.0

        # Create Mock values to satisfy Gym interface
        state = self.reset()
        if isinstance(state, dict):
            self.observation_space = dict()
            for key, value in state.items():
                self.observation_space[key] = gym.spaces.Box(-np.inf, np.inf, shape=[len(value), ])
        else:
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=[len(state), ])
        self.action_space = gym.spaces.Discrete(len(dataset.unlabeled_data))
        self.spec = gym.envs.registration.EnvSpec("RlAl-v0", reward_threshold=np.inf, entry_point="ALGame")


    def reset(self, *args, **kwargs) -> list:
        with torch.no_grad():
            self.n_interactions = 0
            self.added_images = 0
            self.classifier = self.dataset.get_classifier(self.model_rng)
            if self.pretraining == "simclr":
                from classifiers.classifier import load_weights
                load_weights(self.classifier, self.dataset.config)
            elif self.pretraining == "imagenet":
                from classifiers.classifier import load_imagenet_weights
                self.classifier = load_imagenet_weights(self.dataset)
            elif self.pretraining != "none":
                raise ValueError(f"Pretraining method not recognized: {self.pretraining}")
            self.classifier = self.classifier.to(self.device)
            self.initial_weights = self.classifier.state_dict()
            self.optimizer = self.dataset.get_optimizer(self.classifier)
            if self.semi_supervised is not None:
                self.ssl_model = self.semi_supervised.get_ssl_model(self.classifier.backbone)
                self.ssl_optimizer = self.semi_supervised.get_optimizer(self.ssl_model)
                self.initial_ssl_weights = self.classifier.state_dict()
            if self.joint_training:
                self.contrastive_model = self.dataset.get_pretext_encoder(seed=self.model_rng.initial_seed(),
                                                                          backbone=self.classifier.backbone,
                                                                          out_dim=512)
                self.contrastive_model = self.contrastive_model.to(self.device)
            self.reset_al_pool()
        # first training of the model should be done from scratch
        self._fit_classifier(from_scratch=True)
        self.initial_test_accuracy = self.current_test_accuracy
        return self.create_state()


    def create_state(self):
        """
        Collects all necessary information that is exposed to the acquisition functions
        """
        state = [Subset(self.dataset.train_data, self.unlabeled_data),
                 Subset(self.dataset.train_data, self.labeled_data),
                 self.per_class_instances,
                 self.budget, self.added_images,
                 self.initial_test_accuracy, self.current_test_accuracy,
                 self.classifier, self.optimizer]
        return state


    def step(self, action: list[int]):
        """
        Adds one or more samples to the labeled set and retrains the classifier
        """
        reward = 0

        self.n_interactions += 1
        self.added_images += len(action)
        action = sorted(action)[::-1] # add datapoints from last index to first
        for a in action:
            with torch.no_grad():
                self._add_point_to_labeled_pool(a)

        #     if self.fitting_mode in  ["finetuning", "shrinking"]:
        #         reward = self.fit_classifier()
        # if self.fitting_mode == "from_scratch":
        #     reward = self.fit_classifier()
        reward = self.fit_classifier()
        next_state = self.create_state()
        done = self.added_images >= self.budget
        truncated = False
        return next_state, reward, done, truncated, {}


    def _fit_classifier(self, epochs=100, from_scratch=False):
        # self.current_test_loss = 0
        # self.current_test_accuracy = 0
        # return 0.0
        if from_scratch:
            self.classifier.load_state_dict(self.initial_weights)
            early_stop = EarlyStopping(patience=5)
        else:
            # early_stop = EarlyStopping(patience=0)
            early_stop = EarlyStopping(patience=5)

        train_data = Subset(self.dataset.train_data, indices=self.labeled_data)
        if self.pseudo_label_perc > 0.0:
            train_data = ConcatDataset([train_data,
                                        self._generate_pseudo_labels_random(Subset(self.dataset.train_data, self.unlabeled_data),
                                                                         self.classifier,
                                                                         int(self.pseudo_label_perc * len(train_data)))])

        # If drop_last is always True, the first iterations might have no training data
        drop_last = self.dataset.classifier_batch_size < len(self.labeled_data)
        train_dataloader = DataLoader(train_data,
                                      batch_size=self.dataset.classifier_batch_size,
                                      drop_last=drop_last,
                                      generator=self.data_loader_rng,
                                      shuffle=True,
                                      pin_memory=True)
        val_dataloader = DataLoader(self.dataset.val_data, batch_size=2*self.dataset.classifier_batch_size, pin_memory=True)
        test_dataloader = DataLoader(self.dataset.test_data, batch_size=2*self.dataset.classifier_batch_size, pin_memory=True)

        if self.joint_training:
            # Ablation Study
            max_interactions = math.ceil(self.budget / 500.0)
            unlabeled_data = Subset(self.dataset.train_data, indices=self.unlabeled_data)
            unlabeled_data = AugmentedDataset(unlabeled_data,
                                              *self.dataset.get_pretext_transforms(self.dataset.config, img_to_tensor=False))
            sim_clr_loader = torch.utils.data.DataLoader(unlabeled_data, #num_workers=8,
                                        batch_size=self.dataset.config['pretext_training']['batch_size'], pin_memory=True,
                                        collate_fn=collate_custom,
                                        drop_last=True, shuffle=True)
            self.current_test_loss = train_jointly(self.classifier, self.optimizer, self.loss,
                                                   train_dataloader, val_dataloader,
                                                   sim_clr_loader, self.contrastive_model, self.dataset.config["pretext_clr_loss"]["temperature"],
                                                   epochs, self.device, max_interactions,
                                                   self.debug_logger, self.n_interactions, early_stop,
                                                   da_prob=self.da_prob, da_methods=self.da_methods)
        else:
            self.current_test_loss = train_supervised(self.classifier, self.optimizer, self.loss,
                                                      train_dataloader, val_dataloader, epochs, self.device,
                                                      self.debug_logger, self.n_interactions, early_stop,
                                                      da_prob=self.da_prob, da_methods=self.da_methods)

        # create reward on the testing set
        with torch.no_grad():
            self.classifier.eval()
            correct = 0.0
            for batch_x, batch_y in test_dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                yHat = self.classifier(batch_x)
                predicted = torch.argmax(yHat, dim=1)
                # count correct predictions
                correct += (predicted == torch.argmax(batch_y, dim=1)).sum().item()
            accuracy = correct / len(self.dataset.test_data)
            if self.debug_logger is not None:
                self.debug_logger.add_scalar(f"test_acc", accuracy, len(self.labeled_data))
            reward = accuracy - self.current_test_accuracy
            self.current_test_accuracy = accuracy
        return reward


    def fit_classifier(self, epochs=100):
        if self.fitting_mode == "from_scratch":
            return self._fit_classifier(epochs, from_scratch=True)
        elif self.fitting_mode == "finetuning":
            return self._fit_classifier(epochs, from_scratch=False)
        elif self.fitting_mode == "one_epoch":
            return self._fit_classifier(1, from_scratch=False)
        else:
            raise ValueError(f"Fitting mode not recognized: {self.fitting_mode}")


    def _add_point_to_labeled_pool(self, datapoint_id):
        # keep track of the added images
        global_id = self.unlabeled_data[datapoint_id]
        self.per_class_instances[int(torch.argmax(self.dataset.train_data[global_id][1]).cpu())] += 1
        # add the point to the labeled set
        self.labeled_data = torch.cat([self.labeled_data, self.unlabeled_data[datapoint_id:datapoint_id + 1]], dim=0)
        # remove the point from the unlabeled set
        self.unlabeled_data = torch.cat([self.unlabeled_data[:datapoint_id], self.unlabeled_data[datapoint_id + 1:]], dim=0)


    def reset_al_pool(self):
        self.labeled_data = self.dataset.labeled_data
        self.unlabeled_data = self.dataset.unlabeled_data
        self.per_class_instances = [self.dataset.initial_points_per_class] * self.dataset.n_classes


    def _generate_pseudo_labels_max(self, dataset:Subset, classifier, num_points, stratified=False, prob_threshold=0.7, ):
        with torch.no_grad():
            # d = Subset(dataset, torch.randperm(len(dataset))[:3000])
            loader = DataLoader(dataset, batch_size=2 * self.dataset.classifier_batch_size, shuffle=False)
            predictions = None
            for (x, _) in loader:
                x = x.to(self.device)
                y_hat = classifier(x)
                if predictions is None:
                    predictions = torch.zeros(0, y_hat.shape[1]).to(self.device)
                predictions = torch.cat([predictions, y_hat], dim=0)
            num_classes = predictions.shape[1]
            max_values, _ = predictions.max(dim=1)
            sorted_max_values, indices = torch.sort(max_values, descending=True)
            probabilites = F.softmax(predictions, dim=1)
            label_distribution = torch.zeros(num_classes)
            points_per_label = num_points // num_classes
            X = []
            Y = torch.zeros(0, num_classes)
            for idx in indices:
                predicted_label = torch.argmax(predictions[idx]).item()
                if probabilites[idx].item() > prob_threshold:
                    if stratified:
                        if label_distribution[predicted_label] < points_per_label:
                            label_distribution[predicted_label] += 1
                            X.append(idx)
                            Y = torch.cat([Y, F.one_hot(torch.Tensor([predicted_label]).long(), num_classes)], dim=0)
                            if label_distribution.sum() >= points_per_label * num_classes:
                                break
                    else:
                        label_distribution[predicted_label] += 1
                        X.append(idx)
                        Y = torch.cat([Y, F.one_hot(torch.Tensor([predicted_label]).long(), num_classes)], dim=0)
                        if len(X) >= num_points:
                            break

        print(f"Number of pseudolabels: {len(X)}/{num_points} ; Label Distribution: {label_distribution}")
        result = PseudoLabelDataset(Subset(dataset, X), Y)

        return result


    def _generate_pseudo_labels_random(self, dataset:Subset, classifier, num_points, stratified=True, prob_threshold=0.9, ):
        with torch.no_grad():
            num_classes = len(get_dataset_instance_from_subset(dataset).classes)
            label_distribution = torch.zeros(num_classes)
            points_per_label = num_points // num_classes
            X = []
            Y = torch.zeros(0, num_classes)

            # d = Subset(dataset, torch.randperm(len(dataset))[:3000])
            loader = DataLoader(dataset, batch_size=2 * self.dataset.classifier_batch_size, shuffle=False)
            predictions = None
            for (x, _) in loader:
                x = x.to(self.device)
                y_hat = classifier(x)
                if predictions is None:
                    predictions = torch.zeros(0, y_hat.shape[1]).to(self.device)
                predictions = torch.cat([predictions, y_hat], dim=0)
            probabilites = F.softmax(predictions, dim=1)
            max_probs, predicted_labels = torch.max(probabilites, dim=1)

            random_perm = torch.randperm(len(max_probs))
            for idx in random_perm:
                predicted_label = predicted_labels[idx].item()
                max_prob = max_probs[idx].item()
                if max_prob > prob_threshold:
                    if stratified:
                        if label_distribution[predicted_label] < points_per_label:
                            label_distribution[predicted_label] += 1
                            X.append(idx)
                            Y = torch.cat([Y, F.one_hot(torch.Tensor([predicted_label]).long(), num_classes)], dim=0)
                            if label_distribution.sum() >= points_per_label * num_classes:
                                break
                    else:
                        label_distribution[predicted_label] += 1
                        X.append(idx)
                        Y = torch.cat([Y, F.one_hot(torch.Tensor([predicted_label]).long(), num_classes)], dim=0)
                        if len(X) >= num_points:
                            break

        print(f"Number of pseudolabels: {len(X)}/{num_points} ; Label Distribution: {label_distribution}")
        result = PseudoLabelDataset(Subset(dataset, X), Y)

        return result

    def render(self, mode="human"):
        """
        dummy implementation of Gym.render() for the Gym-Interface
        :param mode:
        :return:
        """
        pass


    def get_meta_data(self) -> str:
        return f"{str(self)} \n"
