import numpy as np
import torch
from torch.nn import Module
from torch.optim import Optimizer
from core.agent import BaseAgent
from batchbald_redux.batchbald import get_batchbald_batch
from torch.utils.data import Dataset, Subset

# Based on https://github.com/acl21/deep-active-learning-pytorch
# Author: Akshay L Chandra
class BALD(BaseAgent):

    def __init__(self, agent_seed, config, query_size=1, dropout_trials=25):
        super().__init__(agent_seed, config, query_size)
        assert "current_run_info" in config and "encoded" in config["current_run_info"]
        self.dropout_trials = dropout_trials

    @classmethod
    def inject_config(cls, config:dict):
        """
        Add dropout to classification model
        """
        class_key = "classifier_embedded" if config["current_run_info"]["encoded"] else "classifier"
        config[class_key]["dropout"] = 0.3


    def predict(self, unlabeled_data:Dataset,
                      labeled_data:Dataset,
                      per_class_instances: dict,
                      budget:int, added_images:int,
                      initial_test_acc:float, current_test_acc:float,
                      classifier: Module, optimizer: Optimizer,
                      sample_size=5000) -> list[int]:

        with torch.no_grad():
            sample_size = min(sample_size, len(unlabeled_data))
            sample_ids = np.random.choice(len(unlabeled_data), sample_size, replace=False)
            unlabeled_data = Subset(unlabeled_data, sample_ids)

            classifier.train()
            for m in classifier.modules():
                if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.BatchNorm1d):
                    m.eval()

            device = classifier.device
            y_hat_collection = None
            for trial in range(self.dropout_trials):
                y_hat = self._predict(unlabeled_data, classifier)
                y_hat = torch.nn.functional.softmax(y_hat, dim=-1)
                if y_hat_collection is None:
                    y_hat_collection = torch.zeros((len(unlabeled_data), self.dropout_trials, y_hat.size(-1))).to(device)
                y_hat_collection[:, trial, :] = y_hat
            res = get_batchbald_batch(y_hat_collection, self.query_size, 100)
        ids = res.indices
        return sample_ids[ids]

