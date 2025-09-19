import numpy as np
import torch
from torch.nn import Module
from torch.optim import Optimizer
from core.agent import BaseAgent
from torch.utils.data import Dataset, Subset

class ShannonEntropy(BaseAgent):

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
            pred = self._predict(unlabeled_data, classifier)
            pred = torch.softmax(pred, dim=1)
            eps = 1e-7
            entropy = -torch.mean(pred * torch.log(eps + pred) + (1 + eps - pred) * torch.log(1 + eps - pred), dim=1)
            chosen = torch.topk(entropy, self.query_size).indices.tolist()
        return sample_ids[chosen]

