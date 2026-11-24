"""Calcula a sensibilidade dos trials do E1 que o E2 reaproveita, sem rodar ataque nenhum.

A sensibilidade só depende do modelo do servidor e dos dados do cliente, que são
determinísticos pela config e pela seed; então dá para reconstruí-los a partir do CSV.

Uso:  .venv/bin/python experiments/add_sensitivity.py results/e1.csv results/e1_sens.csv

Grava trial_id + sens_* + usens_* num CSV à parte (o e1.csv não é tocado) e pula o que
já estiver lá. Ressalva: no E1, o primeiro trial de cada processo teve a inicialização do
modelo alterada pelo carregamento do LPIPS (corrigido no trial.py); nesses poucos trials,
a sensibilidade daqui é de uma inicialização ligeiramente diferente da atacada.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.trial import build_trial, sensitivity_columns  # noqa: E402
from gia.utils import append_csv, done_ids  # noqa: E402

ATAQUES = ["idlg", "ig"]  # os do E2
CHAVES = ["dataset", "arch", "round", "B", "epochs", "alpha", "n_clients", "lr", "dp_epsilon"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("e1_csv")
    ap.add_argument("out")
    args = ap.parse_args()

    df = pd.read_csv(args.e1_csv)
    df = df[df["attack"].isin(ATAQUES)].drop_duplicates("trial_id")
    feitos = done_ids(args.out)
    df = df[~df["trial_id"].isin(feitos)].sort_values("dataset")  # um dataset por vez na RAM
    print(f"{len(df)} trials para calcular")
    for _, row in df.iterrows():
        cfg = {k: (None if pd.isna(row[k]) else row[k]) for k in CHAVES}
        for k in ["round", "B", "epochs", "n_clients"]:
            cfg[k] = int(cfg[k])
        seed = int(row["seed"])
        _, _, model, xb, yb = build_trial(cfg, seed)
        cols = sensitivity_columns(model, xb, yb, cfg, seed)
        append_csv([{"trial_id": row["trial_id"], **cols}], args.out)
        print(f"{cfg['dataset']:8s} {cfg['arch']:13s} {row['attack']:5s} seed={seed:<5d} "
              f"sens_total={cols['sens_total']:.3g}", flush=True)


if __name__ == "__main__":
    main()
