import os
from os.path import exists, join
import pandas as pd
import numpy as np

from core.evaluation import combine_agents_into_df, std_for_column, average_out_columns


def get_auc(acc_file):
    accuracies = pd.read_csv(acc_file, header=0, index_col=0)
    values = accuracies.values
    return np.sum(values, axis=0) / values.shape[0]

def generate_table(df:pd.DataFrame, out_file):
    pass
    # agents = df["agents"].unique()
    # addons = df["addons"].unique()
    # result_table = pd.DataFrame(index=agents, columns=addons)
    # result_table["Sum"] = [0.0]*len(agents)
    # for dataset in datasets:
    #     dataset_folder = os.path.join("runs", dataset)
    #     if not os.path.isdir(dataset_folder):
    #         continue
    #     agent_aucs = dict()
    #     for a in agents:
    #         agent_aucs[a] = "-"
    #
    #     for agent in agents:
    #         agent_folder = join(dataset_folder, agent)
    #         if exists(agent_folder):
    #             acc_file = join(agent_folder, "accuracies.csv")
    #             if exists(acc_file):
    #                 auc = get_auc(acc_file)
    #                 result_table.loc[agent, "Sum"] += np.median(auc).item()
    #                 result_table.loc[agent, dataset] = "%1.3f $\pm$ %1.3f"%(np.median(auc).item(), np.std(auc).item())
    #         else:
    #             print(f"{agent} is missing for {dataset}")
    #
    # if len(result_table) > 0:
    #     result_table = result_table.sort_values("Sum", ascending=False)
    #     result_table = result_table.drop(columns=["Sum"])
    #
    #     result_table_file = os.path.join("results", out_file)
    #     if os.path.exists(result_table_file):
    #         os.remove(result_table_file)
    #     result_table.to_csv(result_table_file)

def normalized_table(agents, dataset, out_file):
    result_table = pd.DataFrame(index=agents, columns=[dataset])
    result_table["Sum"] = [0.0]*len(agents)
    dataset_folder = os.path.join("runs", dataset)
    if not os.path.isdir(dataset_folder):
        raise ValueError

    acc_file = join(dataset_folder, "RandomAgent", "accuracies.csv")
    random_auc = np.median(get_auc(acc_file)).item()

    agent_aucs = dict()
    for a in agents:
        agent_aucs[a] = "-"

    for agent in agents:
        agent_folder = join(dataset_folder, agent)
        if exists(agent_folder):
            acc_file = join(agent_folder, "accuracies.csv")
            if exists(acc_file):
                auc = get_auc(acc_file)
                auc /= random_auc
                result_table.loc[agent, "Sum"] += np.median(auc).item()
                result_table.loc[agent, dataset] = "%1.2f $\pm$ %1.2f"%(np.median(auc).item(), np.std(auc).item())
        else:
            print(f"{agent} is missing for {dataset}")

    if len(result_table) > 0:
        result_table = result_table.sort_values("Sum", ascending=False)
        result_table = result_table.drop(columns=["Sum"])

        result_table_file = os.path.join("results", out_file)
        if os.path.exists(result_table_file):
            os.remove(result_table_file)
        result_table.to_csv(result_table_file)


def new_list():
    return list()


def get_single_performance(dataset, agent, configuration, base_folder="runs_resnet"):
    df = combine_agents_into_df([dataset], [agent], None, max_loaded_runs=20, base_folder=base_folder)
    df = df[df["addons"] == configuration]
    df = std_for_column(df, "auc")
    df = average_out_columns(df, ["trial", "query_size", "dataset"])
    assert len(df) == 1
    print(dataset, agent, configuration, "%1.3f +- %1.3f"%(df["auc"].item(), df["auc_std"].item()))


get_single_performance("Cifar10", "RandomAgent", "")
get_single_performance("Cifar10", "RandomAgent", "imagenet")
get_single_performance("Cifar10", "RandomAgent", "simclr")
get_single_performance("Cifar10", "RandomAgent", "simclr")
print()
