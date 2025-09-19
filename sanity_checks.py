from collections import OrderedDict

import torchvision.models
from tqdm import tqdm
import torch, yaml, time
from scipy import stats
import numpy as np
from sklearn.metrics import pairwise_distances

import classifiers.classifier
import sim_clr.encoder
from classifiers.classifier import construct_model, ForwardDummies
from datasets import Caltech256, Cifar10


def try_vits():
    from classifiers.classifier import EncodeDummies
    from torchsummary import summary
    from torchvision.models.resnet import resnet18
    from torchvision.models.vision_transformer import vit_b_16
    from torchvision.models.efficientnet import efficientnet_v2_s
    import torchvision.models as tv_models
    from classifiers.vit import vit_b_8
    # model = tv_models.efficientnet_v2_s(weights=tv_models.EfficientNet_V2_S_Weights)
    # sd = model.state_dict()
    # # weights = torch.load("encoder_checkpoints/cifar100/convnext_21_07_25/model_seed1.pth.tar",
    # #                      weights_only=True, map_location='cpu')
    # result = OrderedDict()
    # for key, value in sd.items():
    #     if not key.startswith('classifier.'):
    #         result[key] = value

    second = tv_models.efficientnet_v2_s(num_classes=10)
    model = second.to("cpu")
    # model.load_state_dict(result, strict=False)
    # torch.save(result, "encoder_checkpoints/imagenet/efficient_net_v2.pth.tar")
    # del model.classifier
    # setattr(model, '_forward_impl', ForwardDummies.efficientnet_v2_no_head.__get__(model))
    # sd = model.state_dict()
    # summary(model, (3, 224, 224))
    print()

try_vits()

def convert_model_checkpoint():
    # with open(f"configs/cifar100.yaml", 'r') as f:
    #     config = yaml.load(f, yaml.Loader)

    # dataset = Caltech256(
    #     "../datasets",
    #     config,
    #     pool_rng=np.random.default_rng(1),
    #     encoded=False,)
    #
    # model_rng = torch.Generator()
    #
    # # model_model = construct_model(model_rng, dataset, config["classifier"], add_head=False)[0]
    # model_model = dataset.get_pretext_encoder(config, seed=1)
    # target_state_dict = model_model.backbone.state_dict()
    root = "encoder_checkpoints/cifar100/17.02.25/"
    source_state_dict = torch.load(root+"model_seed1.pth.tar", map_location="cpu",
                                   weights_only=True)
    result_dict = OrderedDict()
    for k in list(source_state_dict.keys()):
        if k.startswith('backbone.'):
            result_dict[k[len('backbone.'):]] = source_state_dict[k]  # remove prefix

    # for (_, s_v), (t_k, _) in zip(source_state_dict.items(), target_state_dict.items()) :
    #     result_dict[t_k] = s_v

    torch.save(result_dict, root+"converted.pth.tar")

# convert_model_checkpoint()


def download_weights():
    import torchinfo
    from torchvision.models import resnet34, resnet50
    model = resnet50(pretrained=True)
    torchinfo.summary(model)
    torch.save(model.state_dict(), "encoder_checkpoints/imagenet/resnet50.pth")

# download_weights()


def lsun():
    from huggingface_hub import snapshot_download
    file_path = snapshot_download(repo_id="pcuenq/lsun-bedrooms", repo_type="dataset", local_dir="../datasets/lsun_bedrooms")
    print(file_path)
    file_path = snapshot_download(repo_id="tglcourse/lsun_church_train", repo_type="dataset", local_dir="../datasets/lsun_church")
    print(file_path)

# lsun()



def _init_centers(X, K):
    ind = torch.argmax(torch.linalg.norm(X, dim=1)).item()
    X = X.cpu().numpy()
    center_points = [X[ind]]
    selected_indices = [ind]
    min_distances = [0.] * len(X)
    current_center = 0
    while len(center_points) < K:
        if len(center_points) == 1:
            D2 = pairwise_distances(X, center_points).ravel().astype(float)
        else:
            newD = pairwise_distances(X, [center_points[-1]]).ravel().astype(float)
            for i in range(len(X)):
                if D2[i] >  newD[i]:
                    min_distances[i] = current_center
                    D2[i] = newD[i]
        D2 = D2.ravel().astype(float)
        Ddist = (D2 ** 2)/ sum(D2 ** 2)
        customDist = stats.rv_discrete(name='custm', values=(np.arange(len(D2)), Ddist))
        ind = customDist.rvs(size=1)[0]
        center_points.append(X[ind])
        selected_indices.append(ind)
        current_center += 1
    return selected_indices

@torch.jit.script
def _init_plus(x:torch.Tensor, k:int):
    """Credits to Jonas Falkner
    Code adapted from https://github.com/jokofa/torch_kmeans/tree/master
    """
    n, d = x.size()
    x = torch.unsqueeze(x, 0) # add batch dim
    centers = torch.empty((1, k, d), dtype=x.dtype).to(x.device)

    # select first center randomly
    idx = (int) (torch.argmax(torch.linalg.norm(x, dim=1)).item())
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

# x = torch.rand(size=(10000, 512))
# start = time.time()
# for _ in tqdm(range(10)):
#     _init_centers(x, 500)
# end = time.time()
#
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print("device: ", device)
# x = x.to(device)
# # warmup
# _init_plus(x, 10)
# start = time.time()
# for _ in tqdm(range(10)):
#     _init_plus(x, 500)
# end = time.time()


# 100%|██████████| 10/10 [00:23<00:00,  2.32s/it]
# (non)cuda
# 100%|██████████| 10/10 [00:26<00:00,  2.61s/it]
