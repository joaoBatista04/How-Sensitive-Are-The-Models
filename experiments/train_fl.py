import argparse
import os
import sys

import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.fl import fedavg

ACC_CSV = "results/fl_accuracy.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], metavar="CHAVE=VALOR",
                    help="sobrescreve chaves do YAML (ex.: --set dp_sigma=0.01)")
    ap.add_argument("--acc-csv", default=ACC_CSV,
                    help="CSV da acurácia (um por máquina, para não conflitar no git)")
    args = ap.parse_args()
    acc_csv = args.acc_csv
    cfg = yaml.safe_load(open(args.config))
    for item in args.set:
        k, v = item.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hist = pd.DataFrame(fedavg(cfg, device))
    if os.path.exists(acc_csv):
        antigo = pd.read_csv(acc_csv)
        mesmo = (antigo["dataset"] == cfg["dataset"]) & (antigo["arch"] == cfg["arch"])
        for k in ("dp_epsilon", "dp_sigma", "dp_scope", "max_grad_norm"):
            col = antigo[k] if k in antigo else pd.Series(float("nan"), index=antigo.index)
            v = hist[k].iloc[0] if k in hist else None
            mesmo &= col.isna() if pd.isna(v) else col == v
        hist = pd.concat([antigo[~mesmo], hist], ignore_index=True)
    os.makedirs(os.path.dirname(acc_csv) or ".", exist_ok=True)
    hist.to_csv(acc_csv, index=False)


if __name__ == "__main__":
    main()
