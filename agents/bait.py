##################################################################
# All Credits to Jordan Ash
# Code adapted from https://github.com/JordanAsh/badge/tree/master
##################################################################

import gc
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset
from torch.nn import Module
from torch.optim import Optimizer
from core.agent import BaseAgent
import torch.nn.functional as F
from core.helper_functions import get_dataset_instance_from_subset
from tqdm import tqdm

def select(X, K, fisher, iterates, lamb=1.0, n_labeled=0):
    device = X.device
    indsAll = []
    dim = X.shape[-1]
    rank = X.shape[-2]

    currentInv = torch.inverse(lamb * torch.eye(dim).to(device) + iterates.to(device) * n_labeled / (n_labeled + K))
    X = X * np.sqrt(K / (n_labeled + K))
    fisher = fisher.to(device)

    # forward selection, over-sample by 2x
    # print('forward selection...', flush=True)
    over_sample = 2
    for i in range(int(over_sample * K)):
        # check trace with low-rank updates (woodbury identity)
        xt_ = X.to(device)
        innerInv = torch.inverse(torch.eye(rank).to(device) + xt_ @ currentInv @ xt_.transpose(1, 2)).detach()
        innerInv[torch.where(torch.isinf(innerInv))] = torch.sign(
            innerInv[torch.where(torch.isinf(innerInv))]) * np.finfo('float32').max
        traceEst = torch.diagonal(xt_ @ currentInv @ fisher @ currentInv @ xt_.transpose(1, 2) @ innerInv, dim1=-2,
                                  dim2=-1).sum(-1)
        # clear out gpu memory
        xt = xt_.cpu()
        del xt, innerInv
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        gc.collect()

        # get the smallest unselected item
        traceEst = traceEst.detach().cpu().numpy()
        for j in np.argsort(traceEst)[::-1]:
            if j not in indsAll:
                ind = j
                break

        indsAll.append(ind)
        # print(i, ind, traceEst[ind], flush=True)

        # commit to a low-rank update
        xt_ = X[ind].unsqueeze(0).to(device)
        innerInv = torch.inverse(torch.eye(rank).to(device) + xt_ @ currentInv @ xt_.transpose(1, 2)).detach()
        currentInv = (currentInv - currentInv @ xt_.transpose(1, 2) @ innerInv @ xt_ @ currentInv).detach()[0]

    # backward pruning
    # print('backward pruning...', flush=True)
    for i in range(len(indsAll) - K):
        # select index for removal
        xt_ = X[indsAll].to(device)
        innerInv = torch.inverse(-1 * torch.eye(rank).to(device) + xt_ @ currentInv @ xt_.transpose(1, 2)).detach()
        traceEst = torch.diagonal(xt_ @ currentInv @ fisher @ currentInv @ xt_.transpose(1, 2) @ innerInv, dim1=-2,
                                  dim2=-1).sum(-1)
        delInd = torch.argmin(-1 * traceEst).item()
        # print(len(indsAll) - i, indsAll[delInd], -1 * traceEst[delInd].item(), flush=True)

        # low-rank update (woodbury identity)
        xt_ = X[indsAll[delInd]].unsqueeze(0).to(device)
        innerInv = torch.inverse(-1 * torch.eye(rank).to(device) + xt_ @ currentInv @ xt_.transpose(1, 2)).detach()
        currentInv = (currentInv - currentInv @ xt_.transpose(1, 2) @ innerInv @ xt_ @ currentInv).detach()[0]

        del indsAll[delInd]

    del xt_, innerInv, currentInv
    torch.cuda.empty_cache()
    gc.collect()
    return indsAll


class Bait(BaseAgent):
    def __init__(self, agent_seed, config:dict, query_size, lambda_=1e-2):
        super().__init__(agent_seed, config, query_size)
        self.lamb = lambda_
        if config["current_run_info"]["dataset"] in ["cifar10", "cifar100"]:
            self.batch_size = 6
        else:
            self.batch_size = 1

    def predict(self, unlabeled_data: Subset,
                labeled_data: Subset,
                per_class_instances: dict,
                budget: int, added_images: int,
                initial_test_acc: float, current_test_acc: float,
                classifier: Module, optimizer: Optimizer,
                sample_size=5000) -> list[int]:
        device = classifier.device
        sample_size = min(sample_size, len(unlabeled_data))
        sample_ids = np.random.choice(len(unlabeled_data), sample_size, replace=False)
        unlabeled_data = Subset(unlabeled_data, sample_ids)

        n_classes = len(get_dataset_instance_from_subset(labeled_data).classes)
        # get low-rank point-wise fishers
        grad_embdedding_unlabeled = self.get_exp_grad_embedding(unlabeled_data, classifier, n_classes)
        grad_embdedding_labeled = self.get_exp_grad_embedding(labeled_data, classifier, n_classes)
        grad_embedding_all = torch.cat([grad_embdedding_unlabeled, grad_embdedding_labeled], dim=0)

        # get fisher
        fisher = torch.zeros(grad_embedding_all.shape[-1], grad_embedding_all.shape[-1])
        rounds = int(np.ceil(len(grad_embedding_all) / self.batch_size))
        # print(f'getting fisher full in {rounds} rounds', flush=True)
        for i in range(rounds):
            xt_ = grad_embedding_all[i * self.batch_size: (i + 1) * self.batch_size].to(device)
            op = torch.sum(torch.matmul(xt_.transpose(1, 2), xt_) / (len(grad_embedding_all)), 0).detach().cpu()
            fisher = fisher + op
            xt_ = xt_.cpu()
            del xt_, op
            torch.cuda.empty_cache()
            gc.collect()
        del grad_embedding_all

        # get fisher only for samples that have been seen before
        init = torch.zeros(grad_embdedding_labeled.shape[-1], grad_embdedding_labeled.shape[-1])
        rounds = int(np.ceil(len(grad_embdedding_labeled) / self.batch_size))
        # print(f'getting fisher labeled in {rounds} rounds', flush=True)
        for i in range(rounds):
            xt_ = grad_embdedding_labeled[i * self.batch_size: (i + 1) * self.batch_size].to(device)
            op = torch.sum(torch.matmul(xt_.transpose(1, 2), xt_) / (len(grad_embdedding_labeled)), 0).detach().cpu()
            init = init + op
            xt_ = xt_.cpu()
            del xt_, op
            torch.cuda.empty_cache()
            gc.collect()

        chosen = select(grad_embdedding_unlabeled, self.query_size, fisher, init, lamb=self.lamb, n_labeled=len(labeled_data))
        return sample_ids[chosen]


    # fisher embedding for bait (assumes cross-entropy loss)
    def get_exp_grad_embedding(self, unlabeled_data, classifier, n_classes):
        classifier.eval()
        all_embeddings = None
        loader_te = DataLoader(unlabeled_data,
                               batch_size=32, shuffle=False)
        with torch.no_grad():
            for x, _ in loader_te:
                x = x.to(classifier.device)
                x_embed = classifier._encode(x)  # using the classifier as encoder model
                logits = classifier(x)  # normal prediction
                if all_embeddings is None:
                    emb_dim = x_embed.shape[-1]
                    all_embeddings = torch.zeros([0, n_classes, emb_dim * n_classes])

                batch_embedding = torch.zeros([len(x), n_classes, emb_dim * n_classes])
                for ind in range(n_classes):
                    batchProbs = F.softmax(logits, dim=1).cpu()
                    for j in range(len(x)):
                        for c in range(n_classes):
                            if c == ind:
                                batch_embedding[j][ind][emb_dim * c: emb_dim * (c + 1)] = torch.clone(x_embed[j]) * (
                                            1 - batchProbs[j][c])
                            else:
                                batch_embedding[j][ind][emb_dim * c: emb_dim * (c + 1)] = torch.clone(x_embed[j]) * (
                                            -1 * batchProbs[j][c])
                        batch_embedding[j][ind] = batch_embedding[j][ind] * torch.sqrt(batchProbs[j][ind])
                all_embeddings = torch.cat([all_embeddings, batch_embedding], dim=0)
        return torch.Tensor(all_embeddings)
