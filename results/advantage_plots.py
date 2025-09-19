import matplotlib
import matplotlib.pyplot as plt
from core.evaluation import combine_agents_into_df, average_out_columns
import pandas as pd
import numpy as np

name_corrections = {
    "RandomAgent": "Random",
    "Coreset_Greedy": "Coreset",
    "ShannonEntropy": "Entropy",
    "MarginScore": "Margin",
    "autoaugment": "RS+AutoAugment",
    "imagenet": "RS+ImageNet",
    "mixup": "RS+Mixup",
    "simclr": "RS+SimCLR",
    "simclr_mixup": "RS+SimCLR+Mixup",
    "simclr_autoaugment": "RS+SimCLR+AutoAugment",
    "imagenet_mixup": "RS+ImageNet+Mixup",
    "imagenet_autoaugment": "RS+ImageNet+AutoAugment",
    "": "Random Sampling"
}

addons = ["imagenet", "autoaugment", "mixup", "simclr"]

def generate_advantage_plot(dataset, best_al_method, filename, percent_x_pos, num_runs=20, base_folder="runs_resnet"):
    df = combine_agents_into_df([dataset], ["RandomAgent"], base_folder=base_folder,
                                max_loaded_runs=num_runs, mean_performance=True) # get only the last Acc
    df = average_out_columns(df, ["trial", "dataset", "agent", "query_size"])
    baseline = df[df["addons"]==""]["auc"].item()

    best_al_df = combine_agents_into_df([dataset], [best_al_method], max_loaded_runs=num_runs,
                                        base_folder=base_folder, mean_performance=True)
    best_al_df = best_al_df[best_al_df["addons"]==""]
    best_al_df = average_out_columns(best_al_df, ["trial", "dataset", "query_size", "addons"])

    best_al_df.columns = ["addons", "auc"]
    best_al_df["addons"] = ["Best AL Method"]*len(best_al_df)
    df = pd.concat([df, best_al_df])
    df.sort_values(by=["auc"], inplace=True)

    for wrong, right in name_corrections.items():
        df.replace(wrong, right, inplace=True)

    labels = df["addons"].values
    improvements = ((df["auc"].values - baseline) / baseline) * 100.0
    values = df["auc"].values
    y_pos = np.arange(len(labels))

    al_method_idx = -1
    for i in range(len(labels)):
        if labels[i] == "Best AL Method":
            al_method_idx = i
            break

    fig, ax = plt.subplots(figsize=(13, 7))
    bars = ax.barh(y_pos, values)
    for i in range(1, len(bars)):
        ax.text(
            percent_x_pos,  # x position
            bars[i].get_y() + 0.1,  # y position
            '%2.0f'%(improvements[i])+"%",  # label text
            ha='center', va='bottom',  # alignment
            fontdict = {
                'color' : 'white',
                'weight' : 'bold',
                'size'   : 20
            }
        )
    ax.set_yticks(y_pos, labels)
    if al_method_idx >= 0:
        ax.get_yticklabels()[al_method_idx].set_color("red")
        ax.get_yticklabels()[al_method_idx].set_fontweight('bold')
    plt.title(dataset)
    # plt.ylabel("Advantage")
    plt.xlabel("Test AUC")
    plt.tight_layout()
    plt.savefig(f"paper/img/{filename}")
    plt.show()


font = {#'family' : 'normal',
    #'weight' : 'normal',
    'size'   : 20}
matplotlib.rc('font', **font)

base_folder = "runs"
generate_advantage_plot("Cifar10", "Badge",
                        f"advantage_cifar10_{base_folder}.jpg", 0.05, base_folder=base_folder)
generate_advantage_plot("Cifar100", "Coreset_Greedy",
                        f"advantage_cifar100_{base_folder}.jpg", 0.035, base_folder=base_folder)
generate_advantage_plot("SmallLSUN", "ShannonEntropy",
                        f"advantage_lsun_{base_folder}.jpg", 0.05, base_folder=base_folder)

# generate_first_order_advantage_plot(datasets, agents, addons, f"advantage_combined.jpg")
