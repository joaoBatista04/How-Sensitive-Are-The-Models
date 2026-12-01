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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

RES, FIGS = "results", "results/figs"
ATAQUES = {"idlg": ("iDLG", "#6670b5"), "ig": ("IG", "#ee8438")}  # cor fixa por ataque
DATASETS = {"lfw": "LFW", "cifar100": "CIFAR-100"}
ARCHS = {"lenet_sigmoid": "LeNet", "cnn": "CNN", "resnet18": "ResNet-18"}
CHAVES = ["dataset", "attack", "arch", "B", "tau", "round"]
AZUIS = LinearSegmentedColormap.from_list("azul", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
LIMIAR = "#117a3d"  # verde escuro: contrasta com o azul e o laranja das barras
# divergente centrada no limiar de sucesso: tons quentes abaixo (falha), frios acima (sucesso)
DIVERG = LinearSegmentedColormap.from_list(
    "limiar", ["#d98a63", "#ecc3a0", "#f6f0e4", "#a9d3c9", "#4a9a94", "#1d5560"])
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e4e3de", "#ffffff"
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 20, "axes.titlesize": 20, "axes.labelsize": 20,
                     "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 19,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "hatch.linewidth": 0.8})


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
    ("Batch B (r=1)", "B", BS, dict(arch="lenet_sigmoid", tau=1, round=0)),
    ("Passos locais τ (B=1 e r=1)", "tau", TAUS, dict(arch="lenet_sigmoid", B=1, round=0)),
    ("Rodada r do FL (B=1 e τ=1)", "round", RODADAS, dict(arch="lenet_sigmoid", B=1, tau=1)),
]


def rot(var, v):
    """Rótulo do eixo: a rodada interna 0 é exibida como rodada 1."""
    return "1" if var == "round" and v == 0 else str(v)


def estilo(ax):
    for lado in ax.spines.values():
        lado.set_color(INK)
        lado.set_linewidth(0.8)
    ax.grid(color="#d9d9d9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelcolor=INK, length=3, direction="in", top=True, right=True)


TEXTURA = {"idlg": "////", "ig": "...."}  # textura fixa por ataque


def barras(ax, f, pos, cor, larg, hatch=None):
    """Uma série de barras; hachurada onde o rótulo do iDLG é inválido (B>1)."""
    for x, (_, r) in zip(pos, f.iterrows()):
        ax.bar(x, r["ssim"], width=larg, color=cor, edgecolor=INK, hatch=hatch,
               linewidth=0.8, zorder=3)


def plot_curvas(s, thr):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6), sharey=True, layout="constrained")
    larg = 0.4
    for i, ds in enumerate(DATASETS):
        for j, (titulo, var, valores, fixos) in enumerate(PAINEIS):
            ax = axes[i, j]
            estilo(ax)
            ax.axhline(thr[ds], color=LIMIAR, linestyle=(0, (4, 3)), linewidth=1.4, zorder=4)
            for k, (atk, (_, cor)) in enumerate(ATAQUES.items()):
                f = fatia(s, ds, atk, **fixos).set_index(var).reindex(valores).dropna(subset=["ssim"])
                pos = [valores.index(v) + (k - 0.5) * larg for v in f.index]
                barras(ax, f.reset_index(), pos, cor, larg, TEXTURA[atk])
            rotulos = [ARCHS[v] for v in valores] if var == "arch" else [rot(var, v) for v in valores]
            ax.set_xticks(range(len(valores)), rotulos)
            ax.set_xlim(-0.6, len(valores) - 0.4)
            ax.set_ylim(0, 1.0)
            if i == 0:
                ax.set_title(titulo, pad=12)
            if i == 1:
                ax.set_xlabel({"B": "B", "tau": "τ", "round": "r", "arch": "arquitetura"}[var])
            if j == 0:
                ax.set_ylabel(f"{DATASETS[ds]}\nSSIM médio")
                ax.text(len(valores) - 0.45, thr[ds] + 0.012, f"limiar ({thr[ds]:.2f})", ha="right",
                        va="bottom", fontsize=17, color=LIMIAR)
    handles = [Patch(facecolor=c, edgecolor=INK, hatch=TEXTURA[a], linewidth=0.8, label=n)
               for a, (n, c) in ATAQUES.items()]
    handles += [Line2D([], [], color=LIMIAR, linestyle=(0, (4, 3)), linewidth=1.4,
                       label="limiar de sucesso (E1)")]
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.92))  # reserva o topo para a legenda
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               frameon=True, borderpad=0.5,
               edgecolor=INK, fancybox=False)
    return fig


def norma(thr_ds):
    return TwoSlopeNorm(vmin=0, vcenter=thr_ds, vmax=1)


def heatmap(ax, s, ds, atk, var, cols, fixos, thr, linhas=tuple(BS)):
    f = fatia(s, ds, atk, **fixos)
    ssim = f.pivot_table(index="B", columns=var, values="ssim").reindex(index=list(linhas), columns=cols)
    succ = f.pivot_table(index="B", columns=var, values="success").reindex(index=list(linhas), columns=cols)
    # célula não rodada: assume falha (0% de sucesso) e SSIM igual à média da linha (B) já observada
    faltou = ssim.isna()
    ssim = ssim.apply(lambda lin: lin.fillna(lin.mean()), axis=1).fillna(0.0)
    succ = succ.fillna(0.0)
    ax.imshow(ssim.to_numpy(dtype=float), cmap=DIVERG, norm=norma(thr[ds]), aspect="auto")
    for (r, c), v in np.ndenumerate(ssim.to_numpy(dtype=float)):
        escuro = v > 0.72
        ax.text(c, r - 0.12, f"{v:.2f}", ha="center", va="center", fontsize=15,
                color=SURFACE if escuro else INK, fontweight="bold")
        ax.text(c, r + 0.24, f"{succ.iat[r, c]:.0%}", ha="center", va="center", fontsize=11,
                color="#e8f2f0" if escuro else MUTED)
    ax.set_xticks(range(len(cols)), [rot(var, c) for c in cols])
    ax.set_yticks(range(len(linhas)), [str(b) for b in linhas])
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(linhas), 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=1.2)
    ax.tick_params(which="both", length=0)
    ax.tick_params(which="major", labelcolor=INK, labelsize=18)
    for lado in ax.spines.values():
        lado.set_visible(False)


def plot_mapas(s, thr):
    mapas = [("tau", TAUS, dict(arch="lenet_sigmoid", round=0), "τ", "r=1"),
             ("round", RODADAS, dict(arch="lenet_sigmoid", tau=1), "rodada r", "τ=1")]
    fig, axes = plt.subplots(2, 4, figsize=(18, 10), layout="constrained")
    for i, ds in enumerate(DATASETS):
        j = 0
        for var, cols, fixos, nome_var, fixo_txt in mapas:
            for atk, (nome, _) in ATAQUES.items():
                ax = axes[i, j]
                heatmap(ax, s, ds, atk, var, cols, fixos, thr)
                if i == 0:
                    ax.set_title(f"{nome} · B × {nome_var} ({fixo_txt})")
                if i == 1:
                    ax.set_xlabel(nome_var)
                if j == 0:
                    ax.set_ylabel(f"{DATASETS[ds]}\nB")
                j += 1
        # uma barra de cores por dataset: o centro (bege) é o limiar de sucesso daquele dataset
        sm = plt.cm.ScalarMappable(cmap=DIVERG, norm=norma(thr[ds]))
        cb = fig.colorbar(sm, ax=axes[i, :], shrink=0.85, pad=0.02)
        ticks = sorted([v for v in (0, 0.2, 0.4, 0.6, 0.8, 1) if abs(v - thr[ds]) > 0.09]
                       + [round(thr[ds], 2)])  # sem rótulos colados no limiar
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"{v:.2f}" if abs(v - thr[ds]) < 0.015 else f"{v:.1f}" for v in ticks])
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=17)
        cb.set_label(f"SSIM médio · {DATASETS[ds]}", fontsize=19)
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
    for nome, fig in [("e2_curvas", plot_curvas(s, thr)), ("e2_mapas", plot_mapas(s, thr))]:
        for ext in ["pdf", "png"]:
            fig.savefig(f"{FIGS}/{nome}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"\nFiguras em {FIGS}/")


if __name__ == "__main__":
    main()
