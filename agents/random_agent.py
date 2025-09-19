from typing import Union
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer
from core.agent import BaseAgent
from torch.utils.data import Dataset

class RandomAgent(BaseAgent):

    def predict(self, unlabeled_data:Dataset,
                      labeled_data:Dataset,
                      per_class_instances: dict,
                      budget:int, added_images:int,
                      initial_test_acc:float, current_test_acc:float,
                      classifier: Module, optimizer: Optimizer) -> Union[int, list[int]]:
        idx = self.agent_rng.choice(len(unlabeled_data), self.query_size)
        return idx

class BatchRandomAgent(BaseAgent):
    def __init__(self, agent_seed, config:dict, batch_size=10):
        super().__init__(agent_seed, config)
        self.batch_size = batch_size


    @classmethod
    def inject_config(cls, config:dict):
        """
        Batch AL mode works better with from_scratch training
        The finetuning approach seemingly does have enough iterations to work reliably
        """
        # config["dataset"]["classifier_fitting_mode"] = "from_scratch"
        # config["dataset_embedded"]["classifier_fitting_mode"] = "from_scratch"
        pass


    def predict(self, unlabeled_data:Dataset,
                      labeled_data:Dataset,
                      per_class_instances: dict,
                      budget:int, added_images:int,
                      initial_test_acc:float, current_test_acc:float,
                      classifier: Module, optimizer: Optimizer) -> Union[Tensor, dict]:
        ids = self.agent_rng.choice(len(x_unlabeled), self.batch_size, replace=False)
        return list(ids)
