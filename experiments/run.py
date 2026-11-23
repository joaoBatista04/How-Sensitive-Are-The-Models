"""Lê um YAML de experimento, roda run_trial em cada configuração e grava o CSV.

Uso:  .venv/bin/python experiments/run.py configs/e1_baselines.yaml results/e1.csv \
          [--dataset lfw] [--images results/img_e1] [--shard 0/4]

O que já está no CSV é pulado, então dá para interromper (Ctrl+C) e retomar.
"""
import argparse
import os
import sys
from math import ceil

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.trial import run_trial  # noqa: E402
from gia.utils import append_csv, done_ids, expand, trial_id  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--images", default=None, help="pasta para salvar original x reconstrução")
    ap.add_argument("--dataset", default=None, help="roda só as configs deste dataset (poupa RAM)")
    ap.add_argument("--shard", default="0/1",
                    help="i/n: roda só o trial i de cada n (para vários processos em paralelo)")
    args = ap.parse_args()
    shard_i, shard_n = map(int, args.shard.split("/"))

    cfg = yaml.safe_load(open(args.config))
    feitos = done_ids(args.out)
    configs = expand(cfg["base"], cfg["grids"])
    if args.dataset:
        configs = [c for c in configs if c["dataset"] == args.dataset]
    print(f"{len(configs)} configurações x {len(cfg['attacks'])} ataques x {len(cfg['seeds'])} seeds")

    contador = -1
    for c in configs:
        for atk in cfg["attacks"]:
            c2 = {**c, "attack": atk, "experiment": cfg["experiment"],
                  "attack_cfg": cfg.get("attack_cfg", {}).get(atk, {})}
            n_rep = max(1, ceil(cfg["min_targets"] / (c2["B"] * len(cfg["seeds"]))))
            for seed in cfg["seeds"]:
                for rep in range(n_rep):
                    contador += 1
                    if contador % shard_n != shard_i:  # trial de outro processo
                        continue
                    s = seed * 1000 + rep
                    if trial_id(c2, s) in feitos:
                        continue
                    rows = run_trial(c2, s, image_dir=args.images)
                    append_csv(rows, args.out)
                    ssim = sum(r["ssim"] for r in rows) / len(rows)
                    print(f"{c2['dataset']:8s} {c2['arch']:13s} {atk:12s} seed={s:<5d} "
                          f"ssim={ssim:.3f} t={rows[0]['time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
