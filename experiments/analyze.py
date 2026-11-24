"""Análise do E2: tabela-resumo, curvas de um fator por vez e mapas de calor.

Uso:  .venv/bin/python experiments/analyze.py

Lê results/e1.csv (limiares e pontos reaproveitados), results/e1_sens.csv (sensibilidade
desses pontos, se existir) e todos os results/e2_*.csv (um por processo/máquina).
Grava results/e2_summary.csv e results/figs/e2_curvas.{pdf,png}, e2_mapas.{pdf,png}.

Métrica das figuras: SSIM médio por config (IC 95%). A taxa de sucesso (SSIM acima do limiar
do E1) fica na tabela e como segunda linha nos mapas: binária, ela zera 43 das 62 configs e
esconde as diferenças, e o limiar por dataset a torna incomparável entre LFW e CIFAR-100.
O iDLG com B>1 aparece marcado (marcador vazado / hachura): a regra de rótulo dele infere um
rótulo só e o repete, então ali a falha é da regra de rótulo, não do vazamento pelo gradiente.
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RES, FIGS = "results", "results/figs"
ATAQUES = {"idlg": ("iDLG", "#2a78d6"), "ig": ("IG", "#eb6834")}  # cor fixa por ataque
DATASETS = {"lfw": "LFW", "cifar100": "CIFAR-100"}
ARCHS = {"lenet_sigmoid": "LeNet", "cnn": "CNN", "resnet18": "ResNet-18"}
CHAVES = ["dataset", "attack", "arch", "B", "tau", "round"]
AZUIS = LinearSegmentedColormap.from_list("azul", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e4e3de", "#ffffff"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})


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
        meia = 1.96 * g["ssim"].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
        linhas.append(dict(zip(CHAVES, chave), n=len(g),
                           ssim=g["ssim"].mean(), ssim_lo=g["ssim"].mean() - meia,
                           ssim_hi=g["ssim"].mean() + meia, lpips=g["lpips"].mean(),
                           success=g["success"].mean(), success_lo=lo, success_hi=hi,
                           label_acc=g["label_correct"].mean(), source=g["source"].iloc[0]))
    s = pd.DataFrame(linhas)
    s["rotulo_invalido"] = (s["attack"] == "idlg") & (s["B"] > 1)  # regra de rótulo do iDLG
    return s


def fatia(s, dataset, attack, **fixos):
    m = (s["dataset"] == dataset) & (s["attack"] == attack)
    for k, v in fixos.items():
        m &= s[k] == v
    return s[m]


# Painéis de um fator por vez: (título, coluna variada, valores no eixo, valores fixos).
# Todos os eixos são categóricos (posições igualmente espaçadas).
BS, TAUS, RODADAS = [1, 4, 8, 16, 32], [1, 2, 5, 10, 15, 20], [0, 5, 10, 15, 20, 30]
PAINEIS = [
    ("Batch B", "B", BS, dict(arch="lenet_sigmoid", tau=1, round=0)),
    ("Passos locais τ (B=1)", "tau", TAUS, dict(arch="lenet_sigmoid", B=1, round=0)),
    ("Rodada do FL (B=1)", "round", RODADAS, dict(arch="lenet_sigmoid", B=1, tau=1)),
    ("Arquitetura (B=1)", "arch", list(ARCHS), dict(B=1, tau=1, round=0)),
]


def estilo(ax):
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)
    for lado in ["left", "bottom"]:
        ax.spines[lado].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelcolor=INK, length=3)


def serie(ax, f, xs, cor, ligar):
    """Uma série num painel: pontos com IC; vazados (e linha pontilhada) onde o rótulo é inválido."""
    pts = [(x, r) for x, (_, r) in zip(xs, f.iterrows())]
    if ligar:
        for (x0, r0), (x1, r1) in zip(pts, pts[1:]):
            invalido = r0["rotulo_invalido"] or r1["rotulo_invalido"]
            ax.plot([x0, x1], [r0["ssim"], r1["ssim"]], color=cor, linewidth=2,
                    linestyle=":" if invalido else "-", zorder=2)
    for x, r in pts:
        ax.plot([x, x], [r["ssim_lo"], r["ssim_hi"]], color=cor, linewidth=1, zorder=2)
        ax.plot(x, r["ssim"], "o", markersize=8, color=cor, zorder=3,
                markerfacecolor=SURFACE if r["rotulo_invalido"] else cor,
                markeredgecolor=cor if r["rotulo_invalido"] else SURFACE, markeredgewidth=1.5)
        ax.annotate(f"n={int(r['n'])}", (x, r["ssim_lo"]), xytext=(0, -9), textcoords="offset points",
                    ha="center", va="top", fontsize=7, color=MUTED)


def plot_curvas(s, thr):
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharey=True, layout="constrained")
    for i, ds in enumerate(DATASETS):
        for j, (titulo, var, valores, fixos) in enumerate(PAINEIS):
            ax = axes[i, j]
            estilo(ax)
            ax.axhline(thr[ds], color=MUTED, linestyle="--", linewidth=1, zorder=1)
            for k, (atk, (_, cor)) in enumerate(ATAQUES.items()):
                f = fatia(s, ds, atk, **fixos).set_index(var).reindex(valores).dropna(subset=["ssim"])
                pos = [valores.index(v) + (k - 0.5) * 0.12 for v in f.index]  # desloca os ataques
                serie(ax, f.reset_index(), pos, cor, ligar=(var != "arch"))
            rotulos = [ARCHS[v] for v in valores] if var == "arch" else [str(v) for v in valores]
            ax.set_xticks(range(len(valores)), rotulos)
            ax.set_xlim(-0.5, len(valores) - 0.5)
            ax.set_ylim(-0.08, 1.0)
            if i == 0:
                ax.set_title(titulo)
            if j == 0:
                ax.set_ylabel(f"{DATASETS[ds]}\nSSIM médio")
                ax.text(len(valores) - 0.55, thr[ds] + 0.015, f"limiar de sucesso ({thr[ds]:.2f})",
                        ha="right", va="bottom", fontsize=8, color=MUTED)
    handles = [Line2D([], [], color=c, marker="o", linewidth=2, markeredgecolor=SURFACE, label=n)
               for n, c in ATAQUES.values()]
    handles += [Line2D([], [], color=ATAQUES["idlg"][1], marker="o", linestyle=":",
                       markerfacecolor=SURFACE, label="iDLG com B>1 (rótulo único repetido)"),
                Line2D([], [], color=MUTED, linestyle="--", label="limiar de sucesso (p95 do acaso, E1)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False)
    return fig


def heatmap(ax, s, ds, atk, var, cols, fixos, linhas=tuple(BS)):
    f = fatia(s, ds, atk, **fixos)
    ssim = f.pivot_table(index="B", columns=var, values="ssim").reindex(index=list(linhas), columns=cols)
    succ = f.pivot_table(index="B", columns=var, values="success").reindex(index=list(linhas), columns=cols)
    ax.imshow(ssim.to_numpy(dtype=float), cmap=AZUIS, vmin=0, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(ssim.to_numpy(dtype=float)):
        rotulo_invalido = atk == "idlg" and linhas[r] > 1  # falha da regra de rótulo
        if rotulo_invalido:
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="///",
                                   edgecolor=MUTED, linewidth=0, alpha=0.5))
        if np.isnan(v):
            ax.text(c, r, "—", ha="center", va="center", fontsize=9, color=MUTED)
            continue
        claro = v > 0.5
        ax.text(c, r - 0.13, f"{v:.2f}", ha="center", va="center", fontsize=9,
                color=SURFACE if claro else INK, fontweight="bold")
        ax.text(c, r + 0.22, f"{succ.iat[r, c]:.0%}", ha="center", va="center", fontsize=7,
                color=SURFACE if claro else MUTED)
    ax.set_xticks(range(len(cols)), [str(c) for c in cols])
    ax.set_yticks(range(len(linhas)), [str(b) for b in linhas])
    ax.tick_params(length=0, labelcolor=INK)
    for lado in ax.spines.values():
        lado.set_visible(False)


def plot_mapas(s):
    mapas = [("tau", TAUS, dict(arch="lenet_sigmoid", round=0), "τ"),
             ("round", RODADAS, dict(arch="lenet_sigmoid", tau=1), "rodada")]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), layout="constrained")
    for i, ds in enumerate(DATASETS):
        j = 0
        for var, cols, fixos, nome_var in mapas:
            for atk, (nome, _) in ATAQUES.items():
                ax = axes[i, j]
                heatmap(ax, s, ds, atk, var, cols, fixos)
                if i == 0:
                    ax.set_title(f"{nome} · B × {nome_var}")
                if i == 1:
                    ax.set_xlabel(nome_var)
                if j == 0:
                    ax.set_ylabel(f"{DATASETS[ds]}\nB")
                j += 1
    sm = plt.cm.ScalarMappable(cmap=AZUIS, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=axes, shrink=0.6, label="SSIM médio")
    fig.text(0.0, -0.03, "Cada célula: SSIM médio (negrito) e taxa de sucesso. Hachura: iDLG com "
             "B>1, em que a regra de rótulo infere um rótulo só e o repete; a falha ali é do rótulo, "
             "não do vazamento, e as células novas desse caso não foram rodadas (—).",
             fontsize=8, color=MUTED, ha="left", va="top", wrap=True)
    return fig


def missing(s, config="configs/e2_relaxamento.yaml"):
    """Configs x ataques do YAML do E2 que ainda não têm nenhum resultado."""
    cfg = yaml.safe_load(open(config))
    feitos = {tuple(r) for r in s[CHAVES].astype(str).to_numpy()}
    faltam = []
    for grade in cfg["grids"]:
        for valores in itertools.product(*grade.values()):
            c = {**cfg["base"], **dict(zip(grade, valores))}
            for atk in ([c.pop("attack")] if "attack" in c else cfg["attacks"]):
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
    cols = CHAVES + ["n", "ssim", "success", "success_lo", "success_hi", "label_acc"]
    print("\n" + s[cols].round(3).to_string(index=False))
    os.makedirs(FIGS, exist_ok=True)
    for nome, fig in [("e2_curvas", plot_curvas(s, thr)), ("e2_mapas", plot_mapas(s))]:
        for ext in ["pdf", "png"]:
            fig.savefig(f"{FIGS}/{nome}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"\nFiguras em {FIGS}/")


if __name__ == "__main__":
    main()
