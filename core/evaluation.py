import itertools, math
import os
from os.path import exists, join
import matplotlib.pyplot as plt
# import seaborn as sns
import pandas as pd
import numpy as np
from tqdm import tqdm
from scipy.stats import t
from core.helper_functions import _insert_oracle_forecast, _create_plot_for_query_size

name_corrections = {
    "RandomAgent": "Random",
    "Coreset_Greedy": "Coreset",
    "ShannonEntropy": "Entropy",
    "MarginScore": "Margin"
}

all_agents = [
    "RandomAgent",
    "ShannonEntropy",
    "MarginScore",
    "LeastConfident",
    "Coreset_Greedy",
    "CoreGCN",
    "Badge",
    "Galaxy"
]

def _find_missing_runs():
    datasets = ["Splice", "SpliceEncoded", "DNA", "DNAEncoded", "USPS", "USPSEncoded", "TopV2", "News",
                "Cifar10", "Cifar10Encoded", "FashionMnist", "FashionMnistEncoded",
                "ThreeClust", "DivergingSin"]
    agents = ["Badge", "BALD", "CoreGCN", "Coreset_Greedy", "DSA", "LSA", "MarginScore", "RandomAgent", "ShannonEntropy", "TypiClust"]
    for dataset in datasets:
        dataset_folder = join("runs", dataset)
        if not exists(dataset_folder):
            print(f"Folder missing {dataset_folder}")
            continue
        for query_size in ["1", "5", "20", "50", "100", "500", "Oracle", "UpperBound"]:
            query_folder = join(dataset_folder, query_size)
            if not exists(query_folder):
                print(f"Folder missing {query_folder}")
                continue
            if query_size not in ["Oracle", "UpperBound"]:
                for agent in agents:
                    agent_folder = join(query_folder, agent)
                    if not exists(agent_folder):
                        print(f"Folder missing {agent_folder}")
                        continue
                    # Check individual runs
                    for i in range(1, 51):
                        run_folder = join(agent_folder, f"run_{i}")
                        if not exists(run_folder):
                            print(f"Folder missing {run_folder}")
                            continue
                        run_acc_file = join(run_folder, "accuracies.csv")
                        if not exists(run_acc_file):
                            print(f"Accuracy file missing {run_acc_file}")
                    # Check collection of runs
                    acc_file = join(agent_folder, "accuracies.csv")
                    if exists(acc_file):
                        accuracies = pd.read_csv(acc_file, header=0, index_col=0)
                        if len(accuracies.columns) < 50:
                            print(f"Missing runs for {acc_file} (found {len(accuracies.columns)})")
                        target_count = None
                        for c in accuracies.columns:
                            count_non_zero = (accuracies[c] != 0).sum()
                            if target_count is None:
                                target_count = count_non_zero
                            if count_non_zero != target_count:
                                print(f"Uneven number of values in run {c} of {agent_folder}")
                    else:
                        print(f"Accuracy file missing {acc_file}")

def sort_according_to_reference(unsorted_list:list, reference:list):
    result = []
    for entry in reference:
        if entry in unsorted_list:
            result.append(entry)
    return result


def _query_to_list(query, current_folder):
    if query is None:
        result_list = list(os.listdir(current_folder))
    elif isinstance(query, list):
        result_list = query
    elif isinstance(query, str):
        result_list = [query]
    else:
        raise ValueError(f"Query not recognized: {query}")
    return result_list

def generate_rank_leaderboard(precision=1, add_std=True, subsample_runs=None):
    datasets_raw = ["Splice", "DNA", "USPS", "Cifar10", "FashionMnist", "TopV2", "News",]
                    #"DivergingSin", "ThreeClust"]
    datasets_encoded = ["SpliceEncoded", "DNAEncoded", "USPSEncoded",
                        "Cifar10Encoded", "FashionMnistEncoded"]
    df_raw = combine_agents_into_df(dataset=datasets_raw, include_oracle=True, subsample_runs=subsample_runs)
    # df_raw = _insert_oracle_forecast(df_raw)
    df_raw = average_out_columns(df_raw, ["iteration"])
    df_raw = average_out_columns(df_raw, ["query_size"])
    df_raw = compute_ranks_over_trials(df_raw)
    print("range of stds", df_raw["rank_std"].min(), "-", df_raw["rank_std"].max())

    df_enc = combine_agents_into_df(dataset=datasets_encoded, include_oracle=True, subsample_runs=subsample_runs)
    df_enc = average_out_columns(df_enc, ["iteration", "query_size"])
    df_enc = compute_ranks_over_trials(df_enc)

    leaderboard = average_out_columns(df_raw, ["dataset"]).sort_values("rank")

    intersection = leaderboard["agent"].isin(df_enc["agent"])
    leaderboard = leaderboard[intersection]
    leaderboard.index = leaderboard["agent"]
    leaderboard = leaderboard.drop(["agent", "auc"], axis=1)
    # add single unencoded datasets
    for dataset in datasets_raw:
        values = []
        for index, _ in leaderboard.iterrows():
            sub_df = df_raw[(df_raw["agent"] == index) & (df_raw["dataset"] == dataset)]
            r = sub_df["rank"]
            r_std = sub_df["rank_std"]
            if len(r) == 0:
                print(f"No runs found for {index} on {dataset}")
                continue
            if add_std:
                values.append(f"{round(r.item(), precision)}+-{round(r_std.item(), 2)}")
            else:
                values.append(round(r.item(), precision))
        leaderboard[dataset] = values
    leaderboard["Unencoded"] = leaderboard["rank"].round(precision)
    # leaderboard["std"] = leaderboard["rank_std"].round(3) # not correct, we need to recompute the std, not just take the averages
    leaderboard = leaderboard.drop(["rank"], axis=1)
    leaderboard = leaderboard.drop(["rank_std"], axis=1)
    # add average of all encoded datasets
    df_enc = average_out_columns(df_enc, ["dataset"])
    values = []
    for index, _ in leaderboard.iterrows():
        r = df_enc[(df_enc["agent"] == index)]["rank"]
        values.append(round(r.item(), precision))
    leaderboard["Encoded"] = values
    leaderboard.to_csv("results/rank.csv")


def generate_auc_leaderboard(sorted_agents:list, precision=3, add_std=True, subsample_runs=None):
    def save_leaderboard(df, dataset_list, postfix):
        df["query_size"] = df["query_size"].astype(int)
        # Just Oracle
        sub_df = df[df["agent"] == "Oracle"]
        sub_df = sub_df.drop("query_size", axis=1)
        available_datasets = pd.unique(sub_df["dataset"])
        available_datasets = sort_according_to_reference(list(available_datasets), dataset_list)
        available_agents = ["Oracle"]
        result_df = pd.DataFrame(columns=["agent"] + available_datasets)
        for agent in available_agents:
            auc_values = sub_df[sub_df["agent"] == agent]
            auc_values.index = auc_values["dataset"]
            auc_values = auc_values.drop(["agent", "dataset"], axis=1)
            auc_values = auc_values.transpose()
            auc_values["agent"] = agent
            result_df = pd.concat([result_df, auc_values])
        result_df = result_df.dropna(axis=1)
        result_df.to_csv(f"results/auc{postfix}_oracle.csv", index=False)

        # All other agents
        query_sizes = pd.unique(df["query_size"])
        for q in query_sizes:
            sub_df = df[df["query_size"] == q]
            sub_df = sub_df.drop("query_size", axis=1)
            available_datasets = pd.unique(sub_df["dataset"])
            available_datasets = sort_according_to_reference(list(available_datasets), dataset_list)
            available_agents = pd.unique(sub_df["agent"])
            available_agents = sort_according_to_reference(list(available_agents), sorted_agents)
            result_df = pd.DataFrame(columns=["agent"]+available_datasets)
            for agent in available_agents:
                auc_values = sub_df[sub_df["agent"] == agent]
                auc_values.index = auc_values["dataset"]
                auc_values = auc_values.drop(["agent", "dataset"], axis=1)
                auc_values = auc_values.transpose()
                auc_values["agent"] = agent
                result_df = pd.concat([result_df, auc_values])
            result_df = result_df.dropna(axis=1)
            result_df.to_csv(f"results/auc{postfix}_qs{q}.csv", index=False)

    datasets_raw = ["Splice", "SpliceEncoded", "DNA", "DNAEncoded", "USPS", "USPSEncoded",
                    "Cifar10", "Cifar10Encoded", "FashionMnist", "FashionMnistEncoded",
                    "TopV2", "News",
                    "DivergingSin", "ThreeClust"]
    df_raw = combine_agents_into_df(dataset=datasets_raw, include_oracle=True, subsample_runs=subsample_runs)
    df_raw = average_out_columns(df_raw, ["iteration"])
    df_raw = std_for_column(df_raw, "auc")
    df_raw = average_out_columns(df_raw, ["trial"])
    df_raw["auc"] = df_raw["auc"].round(precision).astype(str) + "$\\pm${\\small" + df_raw["auc_std"].round(precision).astype(str) + "}"
    df_raw = df_raw.drop("auc_std", axis=1)
    save_leaderboard(df_raw, datasets_raw, postfix="")

    # datasets_encoded = [
    #                     ]
    # df_enc = combine_agents_into_df(dataset=datasets_encoded, include_oracle=True, subsample_runs=subsample_runs)
    # df_enc = average_out_columns(df_enc, ["iteration"])
    # df_enc = std_for_column(df_enc, "auc")
    # df_enc = average_out_columns(df_enc, ["trial"])
    # df_enc["auc"] = df_enc["auc"].round(precision).astype(str) + "+-" + df_enc["auc_std"].round(precision).astype(str)
    # df_enc = df_enc.drop("auc_std", axis=1)
    # save_leaderboard(df_enc, datasets_encoded, postfix="_enc")



def compute_ranks_over_trials(df:pd.DataFrame):
    assert "trial" in df.columns
    df["rank"] = df.groupby(["dataset", "trial"])["auc"].rank(ascending=False)
    df = std_for_column(df, "rank")
    df = average_out_columns(df, ["trial"])
    return df


def _extract_agent_properties(agent_name:str):
    possible_addons = ["simclr", "imagenet", "mixup", "autoaugment"]
    addons = ""
    found_one = True
    while found_one:
        found_one = False
        for a in possible_addons:
            if f"_{a}" in agent_name:
                if len(addons) > 0:
                    addons += "_"
                addons += a
                agent_name = agent_name.replace(f"_{a}", "")
                found_one = True

    return agent_name, addons



def combine_agents_into_df(dataset, agent, query_size=None,
                           max_loaded_runs=20, mean_performance=True,
                           subsample_runs=None, base_folder = "runs"):
    def _load_trials_for_agent(dataset_name, query_size_name, agent_name):
        if query_size_name is not None:
            agent_folder = join(base_folder, dataset_name, query_size_name, agent_name)
        else:
            agent_folder = join(base_folder, dataset_name, agent_name)
        acc_file = join(agent_folder, "accuracies.csv")
        if exists(acc_file):
            accuracies = pd.read_csv(acc_file, header=0, index_col=0)
            accuracies = accuracies.dropna().values
            if max_loaded_runs is not None:
                N = max_loaded_runs
            else:
                N = accuracies.shape[1]
            if subsample_runs is None:
                trials = range(N)
            else:
                # randomly chose a subset of runs
                trials = np.random.choice(N, subsample_runs, replace=False)
            # fill in runs for Oracle for the CD diagram
            while agent_name.startswith("Oracle") and accuracies.shape[1] < N:
                diff = N - accuracies.shape[1]
                accuracies = np.concatenate([accuracies, accuracies[:, :diff]], axis=1)

            agent_name, addons = _extract_agent_properties(agent_name)

            for i, trial in enumerate(trials):
                    df_data["dataset"].append(dataset_name)
                    if query_size_name is not None:
                        df_data["query_size"].append(query_size_name)
                    else:
                        df_data["query_size"].append(1)
                    df_data["agent"].append(name_corrections.get(agent_name, agent_name))
                    if subsample_runs:
                        df_data["trial"].append(i)
                    else:
                        df_data["trial"].append(trial)
                    df_data["addons"].append(addons)
                    if mean_performance:
                        df_data["auc"].append(np.mean(accuracies[:, trial]))
                    else:
                        df_data["auc"].append(accuracies[-1, trial])



    df_data = {
        "dataset": [],
        "query_size": [],
        "agent": [],
        "addons": [],
        "trial": [],
        "auc": []
    }
    dataset_list = _query_to_list(dataset, base_folder)
    for dataset_name in tqdm(dataset_list):
        dataset_folder = join(base_folder, dataset_name)
        query_size_list = _query_to_list(query_size, dataset_folder)
        for query_size_name in query_size_list:
            if query_size_name.startswith("UpperBound") or query_size_name.startswith("Oracle"):
                continue
            query_size_folder = join(dataset_folder, query_size_name)
            # agent_list = _query_to_list(agent, query_size_folder)
            agent_list = list(os.listdir(query_size_folder))
            for agent_name in agent_list:
                should_load = any([agent_name.startswith(n) for n in agent]) if len(agent) > 0 else any([agent_name.startswith(n) for n in all_agents])
                if should_load:
                    _load_trials_for_agent(dataset_name, query_size_name, agent_name)
    df = pd.DataFrame(df_data)
    df = df.sort_values(["dataset", "query_size", "agent", "addons", "trial"])
    return df


def average_out_columns(df:pd.DataFrame, columns:list):
    result_df = df.copy(deep=True)
    for col in columns:
        other_columns = [c for c in result_df.columns if c not in [col, "auc", "rank", "rank_std"] ]
        result_list = []
        grouped_df = result_df.groupby(other_columns)
        for key, sub_df in grouped_df:
            mean = sub_df["auc"].mean()
            sub_df["auc"] = mean
            if "rank" in df.columns:
                mean = sub_df["rank"].mean()
                sub_df["rank"] = mean
            sub_df = sub_df.drop(col, axis=1) # drop averaged col from sub-dataframe
            sub_df = sub_df.drop(sub_df.index[1:]) # drop all the other useless rows
            result_list.append(sub_df)
        result_df = pd.concat(result_list)
    return result_df


def std_for_column(df:pd.DataFrame, column:str):
    result_df = df.copy(deep=True)
    other_columns = [c for c in result_df.columns if c not in [column, "trial", "auc", "rank"] ]
    result_list = []
    grouped_df = result_df.groupby(other_columns)
    for key, sub_df in grouped_df:
        std = sub_df["auc"].std()
        sub_df[f"{column}_std"] = std
        # if "rank" in df.columns:
        #     mean = sub_df["rank"].mean()
        #     sub_df["rank"] = mean
        # sub_df = sub_df.drop(column, axis=1) # drop averaged col from sub-dataframe
        # sub_df = sub_df.drop(sub_df.index[1:]) # drop all the other useless rows
        result_list.append(sub_df)
    result_df = pd.concat(result_list)
    return result_df


def get_rank_std_for_dataset(dataset_name:str):
    df_raw = combine_agents_into_df(dataset=dataset_name, include_oracle=True)
    df_raw = _insert_oracle_forecast(df_raw)
    df_raw = average_out_columns(df_raw, ["iteration", "query_size"])
    df_raw = compute_ranks_over_trials(df_raw)


def correct_name(name):
    if name in name_corrections:
        return name_corrections[name]
    return name

def phd_auc_table(sorted_agents:list, opt_setup:dict, file_name:str):
    out_string = ""
    for agent_name in sorted_agents:
        out_string += f"{correct_name(agent_name)} & "
        for model_arch, dataset_dict in opt_setup.items():
            for dataset, setup in dataset_dict.items():
                if setup == "":
                    path = f"{model_arch}/{dataset}/500/{agent_name}/accuracies.csv"
                else:
                    path = f"{model_arch}/{dataset}/500/{agent_name}_{setup}/accuracies.csv"
                assert exists(path), f"{path} does not exist"
                acc = pd.read_csv(path, header=0, index_col=0)
                acc = acc.dropna().values
                auc = acc.mean()
                auc_per_run = acc.mean(axis=1)
                std = auc_per_run.std()
                out_string += "%1.3f$\\pm$%1.2f & "%(auc, std)
        out_string = out_string[:-2] # remove training "&" sign
        out_string += "\\\\ \n"

    with open(f"paper/img/{file_name}", "w") as f:
        f.write(out_string)



if __name__ == '__main__':

    sorted_agents = [
        "Badge",
        "LeastConfident",
        "ShannonEntropy",
        "Galaxy",
        "MarginScore",
        "CoreGCN",
        "Coreset_Greedy",
        "RandomAgent",
    ]

    optimal_setups = {
        "runs_resnet": {
            "Cifar10": "mixup_simclr",
            "Cifar100": "mixup_simclr",
            "SmallLSUN": "mixup_imagenet"
        },
        "runs": {
            "Cifar10": "mixup_simclr",
            "Cifar100": "mixup_imagenet",
            "SmallLSUN": "mixup_imagenet"
        },
    }

    no_da_ssl = {
        "runs_resnet": {
            "Cifar10": "",
            "Cifar100": "",
            "SmallLSUN": ""
        },
        "runs": {
            "Cifar10": "",
            "Cifar100": "",
            "SmallLSUN": ""
        },
    }

    phd_auc_table(sorted_agents, no_da_ssl, "phd_auc_table_no_da_ssl.txt")
    # phd_auc_table(sorted_agents, optimal_setups, "phd_auc_table.txt")

    # generate_rank_leaderboard(add_std=True)
    # generate_rank_leaderboard(add_std=False, subsample_runs=5)

    # generate_auc_leaderboard(sorted_agents)

    # _find_missing_runs()


