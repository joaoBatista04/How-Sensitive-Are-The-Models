"""Análise do E2: tabela-resumo, curvas de um fator por vez e mapas de calor.

Uso:  .venv/bin/python experiments/analyze.py

Lê results/e1.csv (limiares e pontos reaproveitados), results/e1_sens.csv (sensibilidade
desses pontos, se existir) e todos os results/e2_*.csv (um por processo/máquina).
Grava results/e2_summary.csv e results/figs/e2_curvas.{pdf,png}, e2_mapas.{pdf,png}.
"""
import glob
import itertools
import os

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RES, FIGS = "results", "results/figs"
ATAQUES = {"idlg": ("iDLG", "#2a78d6"), "ig": ("IG", "#eb6834")}  # cor fixa por ataque
DATASETS = {"lfw": "LFW", "cifar100": "CIFAR-100"}
CHAVES = ["dataset", "attack", "arch", "B", "tau", "round"]
AZUIS = LinearSegmentedColormap.from_list("azul", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def thresholds(e1):
    """Limiar de sucesso por dataset: p95 do SSIM das baselines de acaso do E1.
    (Mesma regra de gia.metrics.success_threshold; repetida aqui para não importar o torch.)"""
    acaso = e1[e1["attack"].str.startswith("chance_")]
    return acaso.groupby("dataset")["ssim"].quantile(0.95).to_dict()


def load():
    e1 = pd.read_csv(f"{RES}/e1.csv")
    if os.path.exists(f"{RES}/e1_sens.csv"):
        e1 = e1.merge(pd.read_csv(f"{RES}/e1_sens.csv"), on="trial_id", how="left")
    arquivos = [f for f in glob.glob(f"{RES}/e2_*.csv") if not f.endswith("e2_summary.csv")]
    e2 = pd.concat([pd.read_csv(f) for f in arquivos], ignore_index=True)
    e2 = e2.drop_duplicates(["trial_id", "image_idx"])  # o mesmo trial em dois CSVs
    reuso = e1[e1["attack"].isin(list(ATAQUES))].assign(source="e1")  # B=1, tau=1, rodada 0
    d = pd.concat([e2.assign(source="e2"), reuso], ignore_index=True)
    thr = thresholds(e1)
    d["success"] = d["ssim"] > d["dataset"].map(thr)
    return d, thr


def wilson_ci(k, n, z=1.96):
    """IC de 95% de Wilson para uma proporção k/n. Ao contrário do bootstrap, com 0/10 ou
    10/10 (configs com parada antecipada) ele não colapsa num ponto: 0/10 -> [0, 0.28]."""
    p = k / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    meia = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centro - meia), min(1.0, centro + meia)


def summarize(d):
    linhas = []
    for chave, g in d.groupby(CHAVES):
        lo, hi = wilson_ci(int(g["success"].sum()), len(g))
        linhas.append(dict(zip(CHAVES, chave), n=len(g), success=g["success"].mean(),
                           ci_lo=lo, ci_hi=hi, ssim=g["ssim"].mean(),
                           label_acc=g["label_correct"].mean(), source=g["source"].iloc[0]))
    return pd.DataFrame(linhas)


def fatia(s, dataset, attack, **fixos):
    m = (s["dataset"] == dataset) & (s["attack"] == attack)
    for k, v in fixos.items():
        m &= s[k] == v
    return s[m]


# Painéis de um fator por vez: (título, coluna variada, valores fixos)
PAINEIS = [
    ("Tamanho do batch B", "B", dict(arch="lenet_sigmoid", tau=1, round=0)),
    ("Passos locais τ (B=4)", "tau", dict(arch="lenet_sigmoid", B=4, round=0)),
    ("Rodada do FL", "round", dict(arch="lenet_sigmoid", B=1, tau=1)),
    ("Arquitetura", "arch", dict(B=1, tau=1, round=0)),
]
ARCHS = ["lenet_sigmoid", "cnn", "resnet18"]


def estilo(ax):
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)
    for lado in ["left", "bottom"]:
        ax.spines[lado].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_curvas(s):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2), sharey=True)
    for i, ds in enumerate(DATASETS):
        for j, (titulo, var, fixos) in enumerate(PAINEIS):
            ax = axes[i, j]
            estilo(ax)
            for k, (atk, (nome, cor)) in enumerate(ATAQUES.items()):
                f = fatia(s, ds, atk, **fixos)
                if var == "arch":  # categórico: pontos lado a lado, sem linha ligando
                    f = f.set_index("arch").reindex(ARCHS)
                    x = np.arange(len(ARCHS)) + (k - 0.5) * 0.15
                    ls = "none"
                else:
                    f = f.sort_values(var)
                    x = f[var].to_numpy()
                    ls = "-"
                y = f["success"].to_numpy()
                err = [y - f["ci_lo"].to_numpy(), f["ci_hi"].to_numpy() - y]
                ax.errorbar(x, y, yerr=err, color=cor, linestyle=ls, linewidth=2, marker="o",
                            markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                            capsize=3, elinewidth=1, label=nome)
            if var == "arch":
                ax.set_xticks(range(len(ARCHS)), ["LeNet", "CNN", "ResNet-18"])
            elif var in ("B", "tau"):
                ax.set_xscale("log", base=2)
                vals = sorted(fatia(s, ds, "ig", **fixos)[var].unique())
                ax.set_xticks(vals, [str(int(v)) for v in vals])
                ax.minorticks_off()
            ax.set_ylim(-0.03, 1.03)
            if i == 0:
                ax.set_title(titulo, color=INK, fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{DATASETS[ds]}\ntaxa de sucesso", color=INK)
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


def heatmap(ax, s, ds, atk, var, fixos, linhas=(1, 4, 16)):
    f = fatia(s, ds, atk, **fixos)
    cols = sorted(f[var].unique())
    m = f.pivot_table(index="B", columns=var, values="success").reindex(index=list(linhas), columns=cols)
    ax.imshow(m.to_numpy(dtype=float), cmap=AZUIS, vmin=0, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(m.to_numpy(dtype=float)):
        if np.isnan(v):
            ax.text(c, r, "—", ha="center", va="center", color=MUTED)
        else:
            ax.text(c, r, f"{v:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(cols)), [str(int(c)) for c in cols])
    ax.set_yticks(range(len(linhas)), [str(b) for b in linhas])
    ax.set_xlabel("τ" if var == "tau" else "rodada", color=INK)
    ax.set_ylabel("B", color=INK)
    ax.tick_params(length=0, labelcolor=INK)
    for lado in ax.spines.values():
        lado.set_visible(False)


def plot_mapas(s):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    mapas = [("tau", dict(arch="lenet_sigmoid", round=0)), ("round", dict(arch="lenet_sigmoid", tau=1))]
    for i, ds in enumerate(DATASETS):
        j = 0
        for var, fixos in mapas:
            for atk, (nome, _) in ATAQUES.items():
                heatmap(axes[i, j], s, ds, atk, var, fixos)
                titulo = f"{nome}: B × {'τ' if var == 'tau' else 'rodada'}"
                axes[i, j].set_title(f"{DATASETS[ds]} · {titulo}", color=INK, fontsize=10)
                j += 1
    sm = plt.cm.ScalarMappable(cmap=AZUIS, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=axes, shrink=0.6, label="taxa de sucesso")
    return fig


def missing(s, config="configs/e2_relaxamento.yaml"):
    """Configs x ataques do YAML do E2 que ainda não têm nenhum resultado."""
    cfg = yaml.safe_load(open(config))
    feitos = {tuple(r) for r in s[CHAVES].astype(str).to_numpy()}
    faltam = []
    for grade in cfg["grids"]:
        for valores in itertools.product(*grade.values()):
            c = {**cfg["base"], **dict(zip(grade, valores))}
            for atk in cfg["attacks"]:
                chave = (c["dataset"], atk, c["arch"], c["B"], c["epochs"], c["round"])  # tau = epochs
                if tuple(map(str, chave)) not in feitos:
                    faltam.append(chave)
    return sorted(set(faltam))


def main():
    d, thr = load()
    print("Limiar de sucesso (p95 do SSIM das baselines de acaso no E1):")
    for ds, v in thr.items():
        print(f"  {ds:9s} {v:.4f}")
    s = summarize(d)
    faltam = missing(s)
    print(f"\nConfigs x ataques sem resultado: {len(faltam)}")
    for f in faltam:
        print("  ", dict(zip(CHAVES, f)))
    s.to_csv(f"{RES}/e2_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    os.makedirs(FIGS, exist_ok=True)
    for nome, fig in [("e2_curvas", plot_curvas(s)), ("e2_mapas", plot_mapas(s))]:
        for ext in ["pdf", "png"]:
            fig.savefig(f"{FIGS}/{nome}.{ext}", dpi=200, bbox_inches="tight")
    print(f"Figuras em {FIGS}/")


if __name__ == "__main__":
    main()
