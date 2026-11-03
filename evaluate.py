import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
from torch.utils.tensorboard import SummaryWriter
import experiment_util as util
import argparse
from pprint import pprint
from tqdm import tqdm
import core
import yaml
from core.helper_functions import *
from core.data_augmentation import *
from core.semi_supervised_learning import SSLSimCLR

parser = argparse.ArgumentParser()
parser.add_argument("--data_folder", type=str, default="../datasets")
parser.add_argument("--runs_folder", type=str, default="runs")
parser.add_argument("--run_id", type=int, default=1)
parser.add_argument("--agent_seed", type=int, default=1)
parser.add_argument("--pool_seed", type=int, default=1)
parser.add_argument("--model_seed", type=int, default=1)
parser.add_argument("--agent", type=str, default="badge")
parser.add_argument("--dataset", type=str, default="cifar10")
parser.add_argument("--query_size", type=int, default=500)
parser.add_argument("--encoded", type=int, default=0)
parser.add_argument("--restarts", type=int, default=50)
parser.add_argument("--augment", type=str, default="mixup")  # none, mixup, autoaugment
parser.add_argument("--pretraining", type=str, default="none")  # none, imagenet, simclr
parser.add_argument("--joint", type=bool, default=True)  # Ablation Study
parser.add_argument("--pseudolabeling", type=float, default=0.0)
parser.add_argument("--ssl", type=str, default="")
##########################################################
parser.add_argument("--experiment_postfix", type=str, default="1.0")
args = parser.parse_args()
args.encoded = bool(args.encoded)
args.ssl = bool(args.ssl)

if args.pretraining == "imagenet" and args.agent.lower() == "bald":
    raise NotImplementedError("ImageNet weights don't support dropout at the moment")

run_id = args.run_id
max_run_id = run_id + args.restarts
while run_id < max_run_id:
    with open(f"configs/{args.dataset.lower()}.yaml", 'r') as f:
        config = yaml.load(f, yaml.Loader)
    config["current_run_info"] = args.__dict__
    print("Config:")
    pprint(config)
    print("Config End \n")

    pool_rng = np.random.default_rng(args.pool_seed + run_id)
    model_seed = args.model_seed + run_id
    # This is currently the only way to seed dropout masks in Python
    torch.random.manual_seed(args.model_seed + run_id)
    # Seed numpy-based algorithms like KMeans
    np.random.seed(args.model_seed + run_id)
    data_loader_seed = 1

    AgentClass = get_agent_by_name(args.agent)
    DatasetClass = get_dataset_by_name(args.dataset)

    # Inject additional configuration into the dataset config (See BALD agent)
    AgentClass.inject_config(config)
    DatasetClass.inject_config(config)

    agent = AgentClass(args.agent_seed, config, args.query_size)

    dataset = DatasetClass(args.data_folder, config, pool_rng, args.encoded)
    dataset = dataset.to(util.device)

    if args.experiment_postfix is not None:
        base_path = os.path.join(args.runs_folder, dataset.name, str(args.query_size), f"{agent.name}_{args.experiment_postfix}")
    else:
        base_path = os.path.join(args.runs_folder, dataset.name, str(args.query_size), agent.name)
    if args.augment != "none":
        base_path += f"_{args.augment}"
    if args.ssl:
        base_path += "_ssl"
    if args.pretraining != "none":
        base_path += f"_{args.pretraining}"
    if args.pseudolabeling > 0.0:
        base_path += "_pseudo%1.1f"%(args.pseudolabeling)
    if args.joint:
        base_path += "_joint"
    log_path = os.path.join(base_path, f"run_{run_id}")

    clean_up_board_files(log_path)
    debug_logger = SummaryWriter(log_path)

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

    if args.ssl:
        ssl = SSLSimCLR(config)
    else:
        ssl = None

    env = core.ALGame(dataset,
                      da_list,
                      pool_rng,
                      model_seed=model_seed,
                      data_loader_seed=data_loader_seed,
                      semi_supervised=ssl,
                      pretraining=args.pretraining,
                      pseudo_label_perc=args.pseudolabeling,
                      debug_logger=debug_logger,
                      device=util.device,
                      train_jointly=args.joint)

    print(f"Starting run {run_id}")
    time.sleep(0.1) # prevents printing uglyness with tqdm

    with core.EnvironmentLogger(env, log_path, util.is_cluster) as env:
        done = False
        dataset.reset()
        state = env.reset()
        iterations = math.ceil(env.env.budget / args.query_size)
        iterator = tqdm(range(iterations), miniters=2)
        for i in iterator:
            action = agent.predict(*state)
            state, reward, done, truncated, info = env.step(action)
            iterator.set_postfix({"accuracy": env.accuracies[1][-1]})
            if done or truncated:
                # triggered when sampling batch_size is >1
                break

    # collect results from all runs
    collect_results(base_path, "run_")
    save_meta_data(log_path, agent, env, dataset, config)
    run_id += 1
