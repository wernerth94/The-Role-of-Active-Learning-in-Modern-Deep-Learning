from copy import deepcopy
from scipy import stats
import numpy as np
from sklearn.metrics import pairwise_distances
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from core.agent import BaseAgent
from torch.utils.data import Dataset, DataLoader, Subset


# Adapted from
# https://github.com/JordanAsh/badge
# and https://github.com/cure-lab/deep-active-learning
class Badge(BaseAgent):
    def __init__(self, agent_seed, config, query_size=1):
        super().__init__(agent_seed, config, query_size)
        self.data_loader_rng = torch.Generator()
        self.data_loader_rng.manual_seed(agent_seed)


    def predict(self, unlabeled_data:Dataset,
                      labeled_data:Dataset,
                      per_class_instances: dict,
                      budget:int, added_images:int,
                      initial_test_acc:float, current_test_acc:float,
                      classifier: nn.Module, optimizer: Optimizer,
                      sample_size=10000) -> list[int]:

        assert hasattr(classifier, "_encode"), "The provided model needs the '_encode' function"
        with torch.no_grad():
            sample_size = min(sample_size, len(unlabeled_data))
            sample_ids = np.random.choice(len(unlabeled_data),  sample_size, replace=False)
            x_unlabeled = Subset(unlabeled_data, sample_ids)

            gradEmbedding = self._get_grad_embedding(x_unlabeled, classifier)
            # chosen = self._init_centers(gradEmbedding, self.query_size)
            chosen = self._init_plus(gradEmbedding, self.query_size)
        return sample_ids[chosen]


    def _get_grad_embedding(self, X, model):
        """ gradient embedding (assumes cross-entropy loss) of the last layer"""
        if isinstance(model, nn.DataParallel):
            model = model.module
        model_mode = model.training
        model.eval()
        device = model.device
        all_embeddings = None
        loader_te = DataLoader(X,
                               batch_size=32,
                               generator=self.data_loader_rng)
        with torch.no_grad():
            for (x, _) in loader_te:
                x = x.to(device)
                x_embed = model._encode(x)  # using the classifier as encoder model
                logits = model(x)  # normal prediction
                batch_probs = F.softmax(logits, dim=1)
                predicted_class = torch.argmax(batch_probs,1)
                emb_dim = x_embed.size(-1)
                n_classes = logits.size(-1)

                # combining every embedded point with every class to generate the gradient embeddings for each point
                if all_embeddings is None:
                    all_embeddings = torch.zeros([0, emb_dim * n_classes])
                batch_embedding = torch.zeros([len(x), emb_dim * n_classes])
                for j in range(len(x)):
                    for c in range(n_classes):
                        if c == predicted_class[j]:
                            batch_embedding[j][emb_dim * c : emb_dim * (c+1)] = deepcopy(x_embed[j]) * (1 - batch_probs[j][c])
                        else:
                            batch_embedding[j][emb_dim * c : emb_dim * (c+1)] = deepcopy(x_embed[j]) * (-1 * batch_probs[j][c])
                all_embeddings = torch.cat([all_embeddings, batch_embedding], dim=0)

            model.training = model_mode
            return all_embeddings


    def _init_centers(self, X, K):
        ind = torch.argmax(torch.linalg.norm(X, dim=1)).item()
        X_arr = X.cpu().numpy()
        mu = [X_arr[ind]]
        indsAll = [ind]
        centInds = [0.] * len(X_arr)
        cent = 0
        while len(mu) < K:
            if len(mu) == 1:
                D2 = pairwise_distances(X_arr, mu).ravel().astype(float)
            else:
                newD = pairwise_distances(X_arr, [mu[-1]]).ravel().astype(float)
                for i in range(len(X_arr)):
                    if D2[i] >  newD[i]:
                        centInds[i] = cent
                        D2[i] = newD[i]
            D2 = D2.ravel().astype(float)
            Ddist = (D2 ** 2)/ sum(D2 ** 2)
            customDist = stats.rv_discrete(name='custm', values=(np.arange(len(D2)), Ddist))
            ind = customDist.rvs(size=1)[0]
            mu.append(X_arr[ind])
            indsAll.append(ind)
            cent += 1
        return indsAll


    @torch.jit.script
    def _init_plus(x:torch.Tensor, k:int):
        """Credits to Jonas Falkner
        Code adapted from https://github.com/jokofa/torch_kmeans/tree/master
        """
        n, d = x.size()
        x = torch.unsqueeze(x, 0) # add batch dim
        centers = torch.empty((1, k, d), dtype=x.dtype).to(x.device)

        # select first center randomly
        idx = (int) (torch.argmax(torch.linalg.norm(x, dim=2)).item())
        centers[0, 0] = x[0, idx]
        msk = torch.zeros((n,), dtype=torch.bool).to(x.device)
        msk[idx] = True
        selected_indices = [idx]
        # select the remaining k-1 centers
        for nc in range(1, k):
            dist = torch.cdist(x, centers[0, :nc])[0]
            pot = dist**2
            pot[msk] = 0
            pot = pot.min(dim=-1).values
            idx = (int) (torch.multinomial(pot, 1).item())
            centers[0, nc] = x[0, idx]
            msk[idx] = True
            selected_indices.append(idx)

        return selected_indices
