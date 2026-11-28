"""Treina o FL de um YAML, salva os checkpoints e grava a acurácia de teste por rodada.

Uso:  .venv/bin/python experiments/train_fl.py configs/fl_lenet_lfw.yaml
      .venv/bin/python experiments/train_fl.py configs/fl_silo.yaml --set dp_sigma=0.01  (E3, DP)
      .venv/bin/python experiments/train_fl.py configs/fl_silo_vitima.yaml \
          --set max_grad_norm=1 dp_sigma=0.1 --acc-csv results/fl_acc_vitima_4090.csv   (ablação)

Checkpoints: checkpoints/<dataset>_<arch>[_dp<eps>]/round_XXX.pt (+ fl_config.json)
Acurácia:    results/fl_accuracy.csv (uma linha por rodada; treinos repetidos substituem as linhas)
"""
import argparse
import os
import sys

import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.fl import fedavg  # noqa: E402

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
        cfg[k] = yaml.safe_load(v)  # 0.01 -> float, null -> None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hist = pd.DataFrame(fedavg(cfg, device))
    if os.path.exists(acc_csv):  # tira as linhas antigas deste mesmo treino
        antigo = pd.read_csv(acc_csv)
        mesmo = (antigo["dataset"] == cfg["dataset"]) & (antigo["arch"] == cfg["arch"])
        # dp_scope e max_grad_norm só existem nos treinos da ablação (só a vítima com DP)
        for k in ("dp_epsilon", "dp_sigma", "dp_scope", "max_grad_norm"):
            col = antigo[k] if k in antigo else pd.Series(float("nan"), index=antigo.index)
            v = hist[k].iloc[0] if k in hist else None
            mesmo &= col.isna() if pd.isna(v) else col == v
        hist = pd.concat([antigo[~mesmo], hist], ignore_index=True)
    os.makedirs(os.path.dirname(acc_csv) or ".", exist_ok=True)
    hist.to_csv(acc_csv, index=False)


if __name__ == "__main__":
    main()
