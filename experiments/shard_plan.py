"""Divide as unidades que faltam entre processos, pelo custo estimado na calibração.

Uso:  .venv/bin/python experiments/shard_plan.py configs/e2_relaxamento.yaml \
          --done results/e2_*.csv \
          --proc 5060_a=1.0 --proc 5060_b=1.0 --proc 4090_a=0.36 ... --out plans

--proc nome=velocidade: velocidade relativa à 5060 Ti (1 processo). Grava plans/<nome>.txt
(para o --shard @plans/<nome>.txt do run.py) e imprime os comandos. A divisão é gulosa
(maior unidade primeiro, para o processo que terminaria antes) e supõe o pior caso (sem
parada antecipada) no que falta, então o tempo real tende a ser menor.
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.metrics import success_threshold  # noqa: E402
from gia.utils import done_ssims, experiment_units, unit_remaining  # noqa: E402

# Segundos por trial na 5060 Ti (calibração): a + b * tau, LeNet. tau = epochs no E2 (n = B).
CUSTO = {"idlg": (21.0, 9.1), "ig": (15.0, 14.6)}
FATOR_ARCH = {"lenet_sigmoid": {"idlg": 1.0, "ig": 1.0}, "cnn": {"idlg": 1.0, "ig": 1.1},
              "resnet18": {"idlg": 4.1, "ig": 8.9}}


def custo_trial(c2):
    a, b = CUSTO[c2["attack"]]
    return (a + b * c2["epochs"]) * FATOR_ARCH[c2["arch"]][c2["attack"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--done", nargs="*", default=[], help="CSVs com os trials já feitos")
    ap.add_argument("--proc", action="append", required=True, help="nome=velocidade")
    ap.add_argument("--out", default="plans")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    thr = success_threshold(cfg["early_stop"]["e1_csv"])
    ssims = done_ssims(*args.done)
    unidades = experiment_units(cfg)
    pendentes = []
    for i, c2 in enumerate(unidades):
        faltam = unit_remaining(c2, cfg, ssims, thr)
        if faltam:
            pendentes.append((len(faltam) * custo_trial(c2), i, c2))
    total = sum(p[0] for p in pendentes)
    print(f"{len(unidades)} unidades no YAML, {len(pendentes)} com trials pendentes; "
          f"custo no pior caso: {total / 3600:.1f} h de 5060 Ti")

    procs = {n: float(v) for n, v in (p.split("=") for p in args.proc)}
    carga = {n: 0.0 for n in procs}   # segundos de relógio estimados
    lista = {n: [] for n in procs}
    for custo, i, c2 in sorted(pendentes, key=lambda p: -p[0]):
        n = min(procs, key=lambda n: carga[n] + custo / procs[n])
        carga[n] += custo / procs[n]
        lista[n].append(i)

    os.makedirs(args.out, exist_ok=True)
    skip = " ".join(p for p in args.done if not p.endswith("e2_summary.csv"))
    print(f"\nTempo estimado por processo (pior caso) e comando:")
    for n in procs:
        with open(os.path.join(args.out, f"{n}.txt"), "w") as f:
            f.write(",".join(map(str, sorted(lista[n]))) + f"/{len(unidades)}\n")
        print(f"\n# {n}: {len(lista[n])} unidades, ~{carga[n] / 3600:.1f} h")
        # O nome começa com e2_ para o analyze.py ler junto com os da 1ª rodada.
        print(f"nohup .venv/bin/python experiments/run.py {args.config} results/e2_exp_{n}.csv "
              f"--shard @{args.out}/{n}.txt --skip-from {skip} > logs/e2_exp_{n}.log 2>&1 &")


if __name__ == "__main__":
    main()
