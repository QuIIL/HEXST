import json
import os
import numpy as np
import pandas as pd
import ast

BASE_DIR = "./results"
OUT_CSV = "./results_HEXST_default.csv"


rows = []

for project in os.listdir(BASE_DIR):
    prj_path = os.path.join(BASE_DIR, project)
    for config in os.listdir(prj_path):
        # if "HexSTOR_MSEPL_DIOR_I" != config:
        #     continue
        # if "HexSTOR_6" not in config:
        #     continue

        config_path = os.path.join(prj_path, config)
        print(config_path)
        if not os.path.isdir(config_path):
            continue

        parts = config.split("_")
        if len(parts) < 4:
            print("Skip:", config)
            continue

        model = parts[0]
        loss_op_1 = parts[1]
        loss_op_2 = parts[2]
        loss_op_3 = parts[3]
        loss_op_4 = parts[3]

        log_path = os.path.join(config_path, "log.txt")
        if "mirzazadeh_mouse_brain" in log_path and "_p1" not in log_path and "_p2" not in log_path:
            continue
        with open(log_path, "r") as f:
            for line in f.readlines():
                curr_line = line.strip()

        try:
            metrics_dict = ast.literal_eval(curr_line)
        except:
            continue

        # base row
        base_row = {
            "model": model,
            "project": project,
            "loss_op_1": loss_op_1,
            "loss_op_2": loss_op_2,
            "loss_op_3": loss_op_3,
            "TTA": 0,   # base
        }
        base_row.update(metrics_dict)
        rows.append(base_row)

df = pd.DataFrame(rows)
group_cols = ["model", "loss_op_1", "loss_op_2", "loss_op_3", "TTA"]
metric_cols = ['PCC_F', 'PCC_S', 'PCC_M', 'MI_F', 'MI_M', 'AUC_0vNZ', 'AUC_Q50', 'NRMSE_F', "NRMSE_M", 'JSDIV_M']

df = df.sort_values(by=["project", "model"])

valid_metrics = [c for c in metric_cols if c in df.columns]
base_cols = ["project", "model", "loss_op_1", "loss_op_2", "loss_op_3", "TTA"]

final_cols = base_cols + valid_metrics
df = df[final_cols]

df.to_csv(OUT_CSV, index=False)
print("Saved:", OUT_CSV)
