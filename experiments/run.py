"""Lê um YAML de experimento, roda run_trial em cada unidade (config x ataque) e grava o CSV.

Uso:  .venv/bin/python experiments/run.py configs/e2_relaxamento.yaml results/e2_x.csv \
          [--skip-from results/e2_*.csv] [--shard 0,1,2/8 | --shard @plans/e2_5060_a.txt] \
          [--dataset lfw] [--images results/img_e2] [--set max_grad_norm=0.5]

--shard i,j,k/n roda só as unidades cujo índice módulo n está na lista. Com @arquivo, lê a
lista de um arquivo (gerado pelo experiments/shard_plan.py). Use sempre o mesmo --shard ao
retomar.

--skip-from: CSVs de execuções anteriores. Os trials que já estão neles (ou no próprio CSV de
saída) não rodam de novo e contam para a parada antecipada.

Parada antecipada (bloco early_stop no YAML): depois de early_stop.min_targets alvos, se todos
forem sucesso ou todos falha (limiar do E1 por dataset), a unidade para; senão vai até o
min_targets do topo do YAML.
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.metrics import success_threshold  # noqa: E402
from gia.trial import GPU, checkpoint_path, checkpoint_ready, run_trial  # noqa: E402
from gia.utils import (append_csv, done_ssims, early_stop_reached, experiment_units,  # noqa: E402
                       trial_id, unit_seeds)


def parse_shard(texto):
    if texto.startswith("@"):
        with open(texto[1:]) as f:
            texto = f.read().strip()
    indices, n = texto.split("/")
    return {int(i) for i in indices.split(",") if i}, int(n)


def run_unit(c2, cfg, ssims, thr, args, sens):
    """Roda os trials de uma unidade, parando cedo se o resultado já for claro."""
    sucessos = []  # um booleano por imagem-alvo desta unidade
    for s in unit_seeds(c2, cfg):
        tid = trial_id(c2, s)
        if tid in ssims:
            valores = ssims[tid]
        else:
            rows = run_trial(c2, s, image_dir=args.images, sensitivity=sens)
            append_csv(rows, args.out)
            valores = [r["ssim"] for r in rows]
            print(f"{c2['dataset']:8s} {c2['arch']:13s} {c2['attack']:5s} B={c2['B']:<3d} "
                  f"ep={c2['epochs']:<3d} r={c2['round']:<3} sigma={c2.get('dp_sigma')} seed={s:<5d} "
                  f"ssim={sum(valores) / len(valores):.3f} t={rows[0]['time_s']:.1f}s", flush=True)
        if cfg.get("early_stop"):
            sucessos += [v > thr[c2["dataset"]] for v in valores]
            if early_stop_reached(sucessos, cfg):
                print(f"  parada antecipada: {sum(sucessos)}/{len(sucessos)} sucessos", flush=True)
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--images", default=None, help="pasta para salvar original x reconstrução")
    ap.add_argument("--dataset", default=None, help="roda só as unidades deste dataset (poupa RAM)")
    ap.add_argument("--shard", default="0/1",
                    help="i,j,k/n (unidades desses índices módulo n) ou @arquivo com isso")
    ap.add_argument("--skip-from", nargs="*", default=[],
                    help="CSVs de execuções anteriores cujos trials não rodam de novo")
    ap.add_argument("--set", nargs="*", default=[], metavar="CHAVE=VALOR",
                    help="sobrescreve chaves da base do YAML (ex.: --set max_grad_norm=0.5)")
    args = ap.parse_args()
    meus, shard_n = parse_shard(args.shard)

    cfg = yaml.safe_load(open(args.config))
    for item in args.set:
        k, v = item.split("=", 1)
        cfg["base"][k] = yaml.safe_load(v)  # 0.5 -> float, null -> None
    sens = bool(cfg.get("sensitivity", False))  # E2 em diante: sens_*, usens_* e gpu
    thr = success_threshold(cfg["early_stop"]["e1_csv"]) if cfg.get("early_stop") else None
    ssims = done_ssims(args.out, *args.skip_from)
    unidades = experiment_units(cfg)
    if any(c.get("dp_sigma") is not None and c.get("max_grad_norm") is None for c in unidades):
        raise SystemExit("unidades com DP sem C: passe --set max_grad_norm=<C>")
    print(f"{len(unidades)} unidades (config x ataque) | minhas: {len(meus)} de cada {shard_n} | "
          f"GPU: {GPU} | sensibilidade: {sens} | limiares: {thr} | "
          f"trials já feitos: {len(ssims)}", flush=True)

    pulou = 0
    for i, c2 in enumerate(unidades):
        if i % shard_n not in meus:  # unidade de outro processo
            continue
        if args.dataset and c2["dataset"] != args.dataset:
            continue
        if not checkpoint_ready(c2):  # treino FL ainda não feito: rode o mesmo comando depois
            print(f"pulando unidade {i} (sem checkpoint: {checkpoint_path(c2)})", flush=True)
            pulou += 1
            continue
        run_unit(c2, cfg, ssims, thr, args, sens)
    if pulou:
        print(f"{pulou} unidades puladas por falta de checkpoint: rode o mesmo comando quando "
              f"os treinos FL terminarem.", flush=True)


if __name__ == "__main__":
    main()
