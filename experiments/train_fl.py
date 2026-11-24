"""Treina o FL de um YAML, salva os checkpoints e grava a acurácia de teste por rodada.

Uso:  .venv/bin/python experiments/train_fl.py configs/fl_lenet_lfw.yaml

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
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hist = pd.DataFrame(fedavg(cfg, device))
    if os.path.exists(ACC_CSV):  # tira as linhas antigas deste mesmo treino
        antigo = pd.read_csv(ACC_CSV)
        mesmo = (antigo["dataset"] == cfg["dataset"]) & (antigo["arch"] == cfg["arch"]) & \
            (antigo["dp_epsilon"].isna() if cfg.get("dp_epsilon") is None
             else antigo["dp_epsilon"] == cfg["dp_epsilon"])
        hist = pd.concat([antigo[~mesmo], hist], ignore_index=True)
    os.makedirs(os.path.dirname(ACC_CSV), exist_ok=True)
    hist.to_csv(ACC_CSV, index=False)


if __name__ == "__main__":
    main()
