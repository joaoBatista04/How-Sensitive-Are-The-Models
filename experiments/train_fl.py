"""Treina o FL de um YAML, salva os checkpoints e grava a acurácia de teste por rodada.

Uso:  .venv/bin/python experiments/train_fl.py configs/fl_lenet_lfw.yaml
      .venv/bin/python experiments/train_fl.py configs/fl_silo.yaml --set dp_sigma=0.01  (E3, DP)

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
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for item in args.set:
        k, v = item.split("=", 1)
        cfg[k] = yaml.safe_load(v)  # 0.01 -> float, null -> None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hist = pd.DataFrame(fedavg(cfg, device))
    if os.path.exists(ACC_CSV):  # tira as linhas antigas deste mesmo treino
        antigo = pd.read_csv(ACC_CSV)
        mesmo = (antigo["dataset"] == cfg["dataset"]) & (antigo["arch"] == cfg["arch"])
        for k in ("dp_epsilon", "dp_sigma"):
            col = antigo[k] if k in antigo else pd.Series(float("nan"), index=antigo.index)
            mesmo &= col.isna() if cfg.get(k) is None else col == cfg[k]
        hist = pd.concat([antigo[~mesmo], hist], ignore_index=True)
    os.makedirs(os.path.dirname(ACC_CSV), exist_ok=True)
    hist.to_csv(ACC_CSV, index=False)


if __name__ == "__main__":
    main()
