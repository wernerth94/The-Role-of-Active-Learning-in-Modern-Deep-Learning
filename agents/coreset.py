import numpy as np
from sklearn.metrics import pairwise_distances
import torch
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer
from core.agent import BaseAgent
from torch.utils.data import Dataset, Subset


class Coreset_Greedy(BaseAgent):
    """
    Author: Vikas Desai
    Taken from https://github.com/svdesai/coreset-al
    """

    def predict(self, unlabeled_data:Dataset,
                      labeled_data:Dataset,
                      per_class_instances: dict,
                      budget:int, added_images:int,
                      initial_test_acc:float, current_test_acc:float,
                      classifier: Module, optimizer: Optimizer,
                      sample_size=5000) -> list[int]:

        assert hasattr(classifier, "_encode"), "The provided model needs the '_encode' function"
        with torch.no_grad():
            sample_size = min(sample_size, len(unlabeled_data))
            sample_ids = np.random.choice(len(unlabeled_data), sample_size, replace=False)
            unlabeled_data = Subset(unlabeled_data, sample_ids)

            candidates = self._embed(unlabeled_data, classifier)
            centers = self._embed(labeled_data, classifier)
            dist = pairwise_distances(candidates.detach().cpu(), centers.detach().cpu(), metric='euclidean')
            dist = np.min(dist, axis=1)
            dist = torch.from_numpy(dist)
            chosen = torch.topk(dist, self.query_size).indices.tolist()
        return sample_ids[chosen]
