"""Análise do E4: a sensibilidade prevê o sucesso do ataque? Uma figura por modelo.

Uso:  .venv/bin/python experiments/analyze_e4.py

Não roda nada novo: lê os CSVs do E2 (via analyze.load, com os pontos reaproveitados do E1) e
do E3 (via analyze_e3.load), que já trazem a sensibilidade de cada trial, por camada:
  sens_<camada>   sensibilidade do gradiente da perda (a métrica do SBSeg)
  usens_<camada>  sensibilidade da atualização Δw inteira (τ passos; com DP, o clipping sem ruído)

Figuras (IG), uma coluna por variável de controle, o resto fixo:
  e4_lenet     E2, LFW e CIFAR-100: B, τ, rodada
  e4_cnn       E2 (B=1, τ=1) -> E3 device; σ (rodada 0); rodada (sem DP)
  e4_resnet18  E2 (B=1, τ=1) -> E3 silo;   σ (rodada 0); rodada (sem DP)
Em cima, o SSIM médio do IG. Embaixo, a sensibilidade por camada (na ResNet, por bloco:
raiz da soma dos quadrados das camadas, como na norma total) dividida pela do primeiro valor
da coluna. Uma linha toda em 1,0 = a métrica não enxerga aquela variável.

Pontos do E1 (LeNet, B=1, τ=1, rodada 0) têm outra partição (n_clients=20), logo outros alvos:
aparecem hachurados e não servem de base da razão. Com B fixo, as configs do E2 de uma coluna
usam só os alvos comuns a todas (pareado).

Grava results/e4_correlacoes.csv: Spearman ρ (sensibilidade x SSIM médio) por modelo, por
camada/bloco e métrica: "todas" = todas as configs IG do modelo num experimento/estrato
(n grande) e cada coluna das figuras (n pequeno, só para referência).
"""
import os

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

import analyze as a2
import analyze_e3 as a3
from analyze import FIGS, INK, MUTED, RES, SURFACE, estilo, plt

METRICAS = {"sens": "grad", "usens": "Δw"}
COR = "#257de0"
DIVERGENTE = LinearSegmentedColormap.from_list(  # laranja = caiu, cinza = igual, azul = subiu
    "div", ["#c4501a", "#f4a37a", "#ececec", "#84b9f3", "#1b64be"])
GRUPO = ["experimento", "estrato", "arch", "attack", "config"]
DESCR = ["B", "tau", "round", "sigma", "seed", "source"]


# ---------- dados ----------

def e2():
    d, _ = a2.load()
    d = d[d["attack"] == "ig"].copy()
    d["config"] = d[a2.CHAVES].astype(str).agg("|".join, axis=1)
    return d.assign(experimento="E2", estrato=d["dataset"].map(a2.DATASETS), sigma=np.nan)


def e3():
    d, _, _ = a3.load()
    d = d[d["attack"] == "ig"].copy()
    d["config"] = d[a3.CHAVES].astype(str).agg("|".join, axis=1)
    return d.assign(experimento="E3", estrato=d["experiment"].map(a3.CURTO), source="e3")


def por_trial(d):
    sens = [c for c in d if c.startswith(("sens_", "usens_")) and c != "sens_time_s"]
    return d.groupby(GRUPO + ["trial_id"], dropna=False).agg(
        ssim=("ssim", "mean"), n=("ssim", "size"),
        **{c: (c, "first") for c in sens + DESCR}).reset_index()


def _chave(nome):
    p = nome.split(".")
    if p[0] == "body":
        return (0, int(p[1]))
    if p[0] == "conv1":
        return (0, 0)
    if p[0].startswith("layer"):
        return (int(p[0][5:]), int(p[1]), ["conv1", "conv2", "downsample"].index(p[2]))
    return (99,)


def grupos(t):
    """Acrescenta '<métrica>|<grupo>' em t; devolve {arch: [grupos em ordem de profundidade]}.
    Grupo = camada de peso (LeNet, CNN) ou bloco (ResNet); mais o 'total'."""
    ordem = {}
    for arch in t["arch"].unique():
        sel = t["arch"] == arch
        nomes = sorted([c[5:] for c in t if c.startswith("sens_") and c.endswith(".weight")
                        and t.loc[sel, c].notna().any() and "bn" not in c
                        and "downsample.1" not in c], key=_chave)
        convs = [n for n in nomes if n.startswith("body")]
        gs = {}
        for n in nomes:
            p = n.split(".")[0]
            if arch == "resnet18":
                g = p if p in ("conv1", "fc") else f"bloco {p[5:]}"
            else:
                g = "fc" if p == "fc" else f"conv{convs.index(n) + 1}"
            gs.setdefault(g, []).append(n)
        for m in METRICAS:
            for g, ns in gs.items():
                t.loc[sel, f"{m}|{g}"] = np.sqrt((t.loc[sel, [f"{m}_{n}" for n in ns]] ** 2)
                                                 .sum(axis=1, min_count=len(ns)))
            t.loc[sel, f"{m}|total"] = t.loc[sel, f"{m}_total"]
        ordem[arch] = list(gs) + ["total"]
    return ordem


def filtra(t, f):
    m = pd.Series(True, index=t.index)
    for k, v in f.items():
        m &= t[k] == v
    return t[m]


def eixo(t, base, var, fmt="{:g}"):
    """Categorias de uma variável de controle: um valor por config existente."""
    valores = sorted(filtra(t, base)[var].dropna().unique())
    return [(fmt.format(v), {**base, var: v}) for v in valores]


def coluna(t, cats, parear):
    partes = [(rot, filtra(t, f)) for rot, f in cats]
    if parear:  # só os alvos comuns às configs do E2/E3 (o ponto do E1 tem outros alvos)
        seeds = [set(p["seed"]) for _, p in partes if len(p) and not (p["source"] == "e1").any()]
        comuns = set.intersection(*seeds) if seeds else set()
        partes = [(r, p if (p["source"] == "e1").any() else p[p["seed"].isin(comuns)])
                  for r, p in partes]
    linhas = []
    for rot, p in partes:
        if len(p):
            cols = [c for c in p if "|" in c]
            linhas.append(dict(rotulo=rot, ssim=p["ssim"].mean(), n=int(p["n"].sum()),
                               e1=bool((p["source"] == "e1").any()), **p[cols].mean().to_dict()))
    return pd.DataFrame(linhas)


# ---------- correlações ----------

def rho(x, y):
    ok = pd.concat([pd.Series(x).reset_index(drop=True), pd.Series(y).reset_index(drop=True)],
                   axis=1).dropna()
    if len(ok) < 3 or ok.iloc[:, 0].nunique() < 2 or ok.iloc[:, 1].nunique() < 2:
        return np.nan, len(ok)  # constante na fatia: a métrica não enxerga a variável
    return spearmanr(ok.iloc[:, 0], ok.iloc[:, 1])[0], len(ok)


def corr_linhas(df, modelo, onde, var, linhas_):
    out = []
    for m, g in linhas_:
        if f"{m}|{g}" in df:
            r, n = rho(df[f"{m}|{g}"], df["ssim"])
            out.append(dict(modelo=modelo, onde=onde, variavel=var, metrica=METRICAS[m],
                            camada=g, n=n, rho=r))
    return out


def corr_todas(t, arch, linhas_):
    """Todas as configs IG do modelo, por experimento/estrato (sem o ponto do E1)."""
    out = []
    f = t[(t["arch"] == arch) & (t["source"] != "e1")]
    for (exp, est), g in f.groupby(["experimento", "estrato"]):
        cols = [c for c in g if "|" in c]
        c = g.groupby("config").agg(ssim=("ssim", "mean"), **{k: (k, "mean") for k in cols})
        out += corr_linhas(c, arch, f"{exp} · {est}", "todas", linhas_)
    return out


# ---------- figura ----------

def fmt_razao(r):
    if np.isnan(r):
        return "—"
    return f"{r:.2f}" if 0.095 <= r < 9.95 else f"{r:.0e}".replace("e-0", "e-").replace("e+0", "e")


def heat(ax, col, linhas_):
    base = col[~col["e1"]].iloc[0] if (~col["e1"]).any() else col.iloc[0]
    mat = np.array([[r[f"{m}|{g}"] / base[f"{m}|{g}"] for _, r in col.iterrows()]
                    for m, g in linhas_], dtype=float)
    ax.imshow(np.log10(mat), cmap=DIVERGENTE, vmin=-2, vmax=2, aspect="auto")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, fmt_razao(v), ha="center", va="center", fontsize=7,
                color=MUTED if np.isnan(v) else INK)
    for j, e1 in enumerate(col["e1"]):
        if e1:
            ax.add_patch(Rectangle((j - 0.5, -0.5), 1, len(linhas_), fill=False, hatch="///",
                                   edgecolor=MUTED, linewidth=0, alpha=0.6))
    ax.axhline(len(linhas_) / 2 - 0.5, color=SURFACE, linewidth=3)  # separa grad de Δw
    ax.set_xticks(range(len(col)), col["rotulo"], fontsize=8)
    ax.set_yticks(range(len(linhas_)), [f"{METRICAS[m]} · {g}" for m, g in linhas_], fontsize=8)
    ax.tick_params(length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)


def plot_modelo(t, ordem, arch, titulo, blocos, corr):
    linhas_ = [(m, g) for m in METRICAS for g in ordem[arch]]
    ncol = max(len(c) for _, c in blocos)
    alturas = sum([[1.3, 0.24 * len(linhas_) + 0.4] for _ in blocos], [])
    fig = plt.figure(figsize=(4.4 * ncol + 1.6, sum(alturas) + 1.2), layout="constrained")
    gs = fig.add_gridspec(len(alturas), ncol, height_ratios=alturas)
    topo = []
    for b, (nome_b, colunas) in enumerate(blocos):
        for j, (tit, cats, parear, xlabel) in enumerate(colunas):
            col = coluna(t, cats, parear)
            if col.empty:
                continue
            corr += corr_linhas(col, arch, nome_b, tit, linhas_)
            ax1 = fig.add_subplot(gs[2 * b, j])
            ax2 = fig.add_subplot(gs[2 * b + 1, j], sharex=ax1)
            topo.append(ax1)
            x = np.arange(len(col))
            ax1.plot(x, col["ssim"], color=COR, linewidth=2, zorder=2)
            for xi, (_, r) in zip(x, col.iterrows()):
                ax1.plot(xi, r["ssim"], "o", markersize=8, color=COR, zorder=3,
                         markerfacecolor=SURFACE if r["e1"] else COR, markeredgecolor=COR)
                ax1.annotate(f"{r['ssim']:.2f}", (xi, r["ssim"]), xytext=(0, 7),
                             textcoords="offset points", ha="center", fontsize=7, color=INK)
            estilo(ax1)
            ax1.tick_params(labelbottom=False)
            ax1.set_title(f"{nome_b} · {tit}" if nome_b else tit, fontsize=10)
            heat(ax2, col, linhas_)
            ax2.set_xlabel(xlabel, fontsize=9)
            if j == 0:
                ax1.set_ylabel("SSIM médio (IG)")
            else:
                ax2.tick_params(labelleft=False)
    ymax = max(a.get_ylim()[1] for a in topo)
    for a in topo:
        a.set_ylim(0, ymax * 1.15)
    sm = plt.cm.ScalarMappable(cmap=DIVERGENTE, norm=plt.Normalize(-2, 2))
    cb = fig.colorbar(sm, ax=fig.axes, shrink=0.35, aspect=25, pad=0.01)
    cb.set_ticks([-2, -1, 0, 1, 2], labels=["÷100", "÷10", "igual", "×10", "×100"])
    cb.set_label("sensibilidade / a do 1º valor da coluna", fontsize=9)
    fig.suptitle(titulo, fontsize=12, x=0.0, ha="left")
    fig.text(0, -0.005, "Células: sensibilidade da camada (grad = gradiente da perda; Δw = "
             "atualização inteira) dividida pela do primeiro valor da coluna; 1.00 = não mudou. "
             "Hachura / marcador vazado: ponto do E1, com outros alvos (fora da base).",
             fontsize=8, color=MUTED, ha="left", va="top")
    return fig


def specs(t):
    def e2_lenet(ds):
        b = dict(experimento="E2", estrato=ds, arch="lenet_sigmoid")
        return (ds, [("varia B (τ=1, rodada 0)", eixo(t, {**b, "tau": 1, "round": 0}, "B"), False, "B"),
                     ("varia τ (B=1, rodada 0)", eixo(t, {**b, "B": 1, "round": 0}, "tau"), True, "τ"),
                     ("varia rodada (B=1, τ=1)", eixo(t, {**b, "B": 1, "tau": 1}, "round"), True, "rodada")])

    def realista(arch, perfil, rotulo):
        e3b = dict(experimento="E3", estrato=a3.CURTO[perfil])
        ideal = dict(experimento="E2", estrato="LFW", arch=arch, B=1, tau=1, round=0)
        return ("", [("idealizado → realista (rodada 0, sem DP)",
                      [("E2\nB=1, τ=1", ideal), (rotulo, {**e3b, "round": 0, "sigma": 0})],
                      False, "configuração"),
                     ("varia σ (E3, rodada 0)", eixo(t, {**e3b, "round": 0}, "sigma"), True, "σ"),
                     ("varia rodada (E3, sem DP)", eixo(t, {**e3b, "sigma": 0}, "round"), True,
                      "rodada")])
    return {"lenet": ("lenet_sigmoid", "LeNet-sigmoide · E2", [e2_lenet("LFW"), e2_lenet("CIFAR-100")]),
            "cnn": ("cnn", "CNN · E2 (idealizado) e E3 device (B=16, τ=4), LFW",
                    [realista("cnn", "e3_device", "E3 device\nB=16, τ=4")]),
            "resnet18": ("resnet18", "ResNet-18 · E2 (idealizado) e E3 silo (B=32, τ=20), LFW",
                         [realista("resnet18", "e3_silo", "E3 silo\nB=32, τ=20")])}


def main():
    t = por_trial(pd.concat([e2(), e3()], ignore_index=True))
    ordem = grupos(t)
    os.makedirs(FIGS, exist_ok=True)
    corr = []
    for nome, (arch, titulo, blocos) in specs(t).items():
        corr += corr_todas(t, arch, [(m, g) for m in METRICAS for g in ordem[arch]])
        fig = plot_modelo(t, ordem, arch, titulo, blocos, corr)
        for ext in ["pdf", "png"]:
            fig.savefig(f"{FIGS}/e4_{nome}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    corr = pd.DataFrame(corr)
    corr.to_csv(f"{RES}/e4_correlacoes.csv", index=False)
    tab = corr[corr["variavel"] == "todas"].pivot_table(
        index=["modelo", "onde"], columns=["metrica", "camada"], values="rho", sort=False)
    print("Spearman ρ, sensibilidade x SSIM médio, todas as configs IG do modelo "
          "(NaN = constante):")
    print(tab.round(2).to_string())
    print(f"\nTabela completa em {RES}/e4_correlacoes.csv; figuras em {FIGS}/e4_*")


if __name__ == "__main__":
    main()
