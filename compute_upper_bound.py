import yaml
from pprint import pprint
import experiment_util as util
import argparse
from classifiers.classifier import fit_and_evaluate
from core.data_augmentation import *
from core.helper_functions import *
from core.semi_supervised_learning import SSLSimCLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--data_folder", type=str, default='../datasets')
parser.add_argument("--runs_folder", type=str, default="runs")
parser.add_argument("--run_id", type=int, default=5)
parser.add_argument("--model_seed", type=int, default=1)
parser.add_argument("--dataset", type=str, default="cifar10")
parser.add_argument("--encoded", type=int, default=0)
parser.add_argument("--restarts", type=int, default=1)
parser.add_argument("--patience", type=int, default=20)
parser.add_argument("--ssl_lr", type=float, default=0.0)
parser.add_argument("--ssl", type=str, default="")
parser.add_argument("--augment", type=str, default="mixup")  # none, mixup, autoaugment
parser.add_argument("--pretraining", type=str, default="simclr")  # none, imagenet, simclr
args = parser.parse_args()
args.encoded = bool(args.encoded)
args.ssl = bool(args.ssl)

run_id = args.run_id
max_run_id = run_id + args.restarts
while run_id < max_run_id:
    with open(f"configs/{args.dataset.lower()}.yaml", 'r') as f:
        config = yaml.load(f, yaml.Loader)
    config["current_run_info"] = args.__dict__
    print("Config:")
    pprint(config)
    print("Config End \n")

    pool_rng = np.random.default_rng(run_id)
    model_rng = torch.Generator()
    model_rng.manual_seed(args.model_seed + run_id)
    # This is currently the only way to seed dropout layers in Python
    torch.random.manual_seed(args.model_seed + run_id)

    DatasetClass = get_dataset_by_name(args.dataset)
    dataset = DatasetClass(args.data_folder, config, pool_rng=pool_rng, encoded=args.encoded)
    dataset = dataset.to(util.device)

    ssl_method = None
    base_path = os.path.join(args.runs_folder, dataset.name, "UpperBound")
    if args.augment != "none":
        base_path += f"_{args.augment}"
    if args.pretraining != "none":
        base_path += f"_{args.pretraining}"
    if args.ssl:
        base_path += f"_ssl_{args.ssl_lr}"
        ssl_method = SSLSimCLR(config, starting_lr=args.ssl_lr)
        sampled_idxs = np.random.choice(len(dataset.x_unlabeled), config["dataset"]["budget"], replace=False)
        dataset.x_labeled = torch.cat([dataset.x_labeled, dataset.x_unlabeled[sampled_idxs]], dim=0)
        dataset.y_labeled = torch.cat([dataset.y_labeled, dataset.y_unlabeled[sampled_idxs]], dim=0)
    log_path = os.path.join(base_path, f"run_{run_id}")
    logger = SummaryWriter(log_path)
    clean_up_board_files(log_path)

    print(f"starting run {run_id}")

    if args.augment == "none":
        da_list = []
    elif args.augment == "mixup":
        da_list = [
            DARotate(config),
            DACrop(config),
            DAMixup(config),
        ]
    elif args.augment == "autoaugment":
        da_list = [
            DAAutoAugment(config),
        ]
    else:
        raise ValueError(f"Augmentation {args.augment} not recognized")

    # some convoluted saving to make it compatible with collect_results
    # and to be consistent with logging of other runs
    accuracies = [fit_and_evaluate(dataset, model_rng, da_list, patience=args.patience,
                                   ssl_method=ssl_method, pretrained=args.pretraining,
                                   logger=logger)]
    data_dict = {}
    for k, v in enumerate(accuracies):
        data_dict[k] = [v[-1]]
    df = pd.DataFrame(data_dict)
    df.to_csv(os.path.join(log_path, "accuracies.csv"))

    # save learning curves for training evaluation
    # plot_learning_curves(accuracies, os.path.join(log_path, "learning_curves.jpg"))

    # collect results from all runs
    save_meta_data(log_path, None, None, dataset, config)
    collect_results(base_path, "run_")
    run_id += 1
