"""Lê um YAML de experimento, roda run_trial em cada configuração e grava o CSV.

Uso:  .venv/bin/python experiments/run.py configs/e1_baselines.yaml results/e1.csv \
          [--dataset lfw] [--images results/img_e1] [--shard 0/4]

--shard i/n divide as unidades (config x ataque) entre processos: este roda as unidades
i, i+n, i+2n...; com uma lista (ex.: 0,1,2/8), roda as de todos esses índices. Assim,
máquinas mais rápidas pegam uma fatia maior. Use sempre o mesmo --shard ao retomar.

Parada antecipada (bloco early_stop no YAML): depois de min_targets alvos, se todos forem
sucesso ou todos falha (limiar do E1 por dataset), a config para; senão vai até o
min_targets do topo do YAML.

O que já está no CSV é pulado, então dá para interromper (Ctrl+C) e retomar.
"""
import argparse
import os
import sys
from math import ceil

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.metrics import success_threshold  # noqa: E402
from gia.trial import GPU, run_trial  # noqa: E402
from gia.utils import append_csv, done_ssims, expand, trial_id  # noqa: E402


def parse_shard(texto):
    indices, n = texto.split("/")
    return {int(i) for i in indices.split(",")}, int(n)


def run_unit(c2, cfg, ssims, thr, args, sens):
    """Roda os trials de uma config x ataque, parando cedo se o resultado já for claro."""
    early = cfg.get("early_stop")
    n_rep = max(1, ceil(cfg["min_targets"] / (c2["B"] * len(cfg["seeds"]))))
    sucessos = []  # um booleano por imagem-alvo desta unidade
    for seed in cfg["seeds"]:
        for rep in range(n_rep):
            s = seed * 1000 + rep
            tid = trial_id(c2, s)
            if tid in ssims:
                valores = ssims[tid]
            else:
                rows = run_trial(c2, s, image_dir=args.images, sensitivity=sens)
                append_csv(rows, args.out)
                valores = [r["ssim"] for r in rows]
                print(f"{c2['dataset']:8s} {c2['arch']:13s} {c2['attack']:5s} B={c2['B']:<3d} "
                      f"ep={c2['epochs']:<3d} r={c2['round']:<3} seed={s:<5d} "
                      f"ssim={sum(valores) / len(valores):.3f} t={rows[0]['time_s']:.1f}s",
                      flush=True)
            if early:
                sucessos += [v > thr[c2["dataset"]] for v in valores]
                if len(sucessos) >= early["min_targets"] and len(set(sucessos)) == 1:
                    print(f"  parada antecipada: {sum(sucessos)}/{len(sucessos)} sucessos", flush=True)
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--images", default=None, help="pasta para salvar original x reconstrução")
    ap.add_argument("--dataset", default=None, help="roda só as configs deste dataset (poupa RAM)")
    ap.add_argument("--shard", default="0/1",
                    help="i/n ou i,j,k/n: roda só as unidades desses índices módulo n")
    args = ap.parse_args()
    meus, shard_n = parse_shard(args.shard)

    cfg = yaml.safe_load(open(args.config))
    sens = bool(cfg.get("sensitivity", False))  # E2 em diante: sens_*, usens_* e gpu
    thr = success_threshold(cfg["early_stop"]["e1_csv"]) if cfg.get("early_stop") else None
    ssims = done_ssims(args.out)
    configs = expand(cfg["base"], cfg["grids"])
    if args.dataset:
        configs = [c for c in configs if c["dataset"] == args.dataset]
    print(f"{len(configs)} configurações x {len(cfg['attacks'])} ataques x "
          f"{len(cfg['seeds'])} seeds | GPU: {GPU} | sensibilidade: {sens} | limiares: {thr}")

    unidade = -1
    for c in configs:
        for atk in cfg["attacks"]:
            unidade += 1
            if unidade % shard_n not in meus:  # unidade de outro processo
                continue
            c2 = {**c, "attack": atk, "experiment": cfg["experiment"],
                  "attack_cfg": cfg.get("attack_cfg", {}).get(atk, {})}
            run_unit(c2, cfg, ssims, thr, args, sens)


if __name__ == "__main__":
    main()
