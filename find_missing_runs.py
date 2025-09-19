from os.path import exists, join
import os
import pandas as pd

budgets = {
    "Cifar10": 10000,
    "Cifar100": 30000,
    "SmallLSUN": 20000,
}

base_folder = "runs"
qs = "500"
expected_trials = 20

for ds_name in os.listdir(base_folder):
    ds = join(base_folder, ds_name, qs)
    for agent_name in os.listdir(ds):
        acc_file = join(ds, agent_name, "accuracies.csv")
        if not exists(acc_file):
            print(f"Missing file {acc_file}")
            continue
        accs = pd.read_csv(acc_file, header=0, index_col=0)
        if (budgets[ds_name] not in accs.index):
            print(ds_name, agent_name, "Budget does not appear in index")
        if (accs.iloc[-1].isna().any()):
            print(ds_name, agent_name, "Last row of results contains NaNs")
        if (len(accs.columns) < expected_trials):
            print(ds_name, agent_name, f"Not enough columns ({len(accs.columns)}/{expected_trials})")
