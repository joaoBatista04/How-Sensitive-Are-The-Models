"""Análise do E4: a sensibilidade prevê o sucesso do ataque? Uma figura por modelo.

Uso:  .venv/bin/python experiments/analyze_e4.py

Não roda nada novo: lê os CSVs do E2 (via analyze.load, com os pontos reaproveitados do E1) e
do E3 (results/e3v_silo_*.csv e e3v_device_*.csv: só a vítima usa DP), que já trazem a
sensibilidade de cada trial, por camada:
  sens_<camada>   sensibilidade do gradiente da perda
  usens_<camada>  sensibilidade da atualização Δw inteira (τ passos; com DP, o clipping sem ruído)

Figuras (IG), uma coluna por variável de controle, o resto fixo:
  e4_lenet     E2, LFW e CIFAR-100: B, τ, rodada
  e4_cnn       E2 (B=1, τ=1) -> E3 device; σ (na rodada de maior vazamento sem DP); rodada (sem DP)
  e4_resnet18  E2 (B=1, τ=1) -> E3 silo;   idem
No E3, "sem DP" é sigma = -1 e "só clipping" é sigma = 0.
  e4_camadas   sensibilidade normalizada (norma / √nº de parâmetros) por camada, por modelo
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
import functools
import glob
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

import analyze as a2
from analyze import FIGS, INK, MUTED, RES, SURFACE, estilo, plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.models import build_model  # noqa: E402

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


E3 = {"e3v_silo": "Silo (ResNet-18)", "e3v_device": "Device (CNN)"}
SEM_DP = -1.0  # sigma da linha de base sem DP (sigma = 0 é só clipping)


def e3():
    """E3 "só a vítima se defende" (e3v): IG nas rodadas-chave, sem DP e com sigma."""
    arqs = glob.glob(f"{RES}/e3v_silo_*.csv") + glob.glob(f"{RES}/e3v_device_*.csv")
    if not arqs:
        raise SystemExit(f"nenhum {RES}/e3v_*.csv: rode o E3 primeiro")
    d = pd.concat([pd.read_csv(f) for f in arqs], ignore_index=True)
    d = d.drop_duplicates(["trial_id", "image_idx"])
    d = d[d["attack"] == "ig"].copy()
    d["sigma"] = d["dp_sigma"].fillna(SEM_DP).astype(float)
    d["config"] = d[["experiment", "attack", "sigma", "round"]].astype(str).agg("|".join, axis=1)
    return d.assign(experimento="E3", estrato=d["experiment"].map(E3), source="e3")


def rot_sigma(s):
    return "sem DP" if s == SEM_DP else ("só\nclipping" if s == 0 else f"{s:g}")


def rodada_pior(t, base):
    """Rodada do E3 em que o IG sem DP mais vazou (maior SSIM médio): onde se varia sigma."""
    g = filtra(t, {**base, "sigma": SEM_DP})
    return g.groupby("round")["ssim"].mean().idxmax()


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


@functools.lru_cache(maxsize=None)
def tamanhos(arch, num_classes):
    """Número de parâmetros de cada tensor do modelo (a camada linear depende das classes)."""
    return {k: v.numel() for k, v in build_model(arch, num_classes).named_parameters()}


def grupos(t):
    """Acrescenta '<métrica>|<grupo>' em t; devolve {arch: [grupos em ordem de profundidade]}.
    Grupo = camada de peso (LeNet, CNN) ou bloco (ResNet); mais o 'total'.

    Também acrescenta '<métrica>|<grupo>|norm': a norma dividida pela raiz do número de
    parâmetros do grupo (como o psi_l de Mo et al., 2021), para comparar camadas entre si.
    Dentro de um mesmo grupo é só uma constante, então não muda razões nem correlações."""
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
        for nc in t.loc[sel, "n_classes"].unique():
            tam = tamanhos(arch, int(nc))
            sub = sel & (t["n_classes"] == nc)
            raizes = {g: np.sqrt(sum(tam[n] for n in ns)) for g, ns in gs.items()}
            raizes["total"] = np.sqrt(sum(tam.values()))
            for m in METRICAS:
                for g, raiz in raizes.items():
                    t.loc[sub, f"{m}|{g}|norm"] = t.loc[sub, f"{m}|{g}"] / raiz
        ordem[arch] = list(gs) + ["total"]
    return ordem


def camadas(t, ordem):
    """Sensibilidade normalizada média por camada/bloco (todas as configs IG, sem o ponto do
    E1), por modelo, experimento/estrato e métrica. Comparável entre camadas do mesmo modelo."""
    linhas = []
    f = t[t["source"] != "e1"]
    for (arch, exp, est), g in f.groupby(["arch", "experimento", "estrato"]):
        for m in METRICAS:
            for i, cam in enumerate(ordem[arch]):
                col = f"{m}|{cam}|norm"
                if col in g and g[col].notna().any():
                    linhas.append(dict(modelo=arch, onde=f"{exp} · {est}", metrica=METRICAS[m],
                                       camada=cam, posicao=i, sens_norm=g[col].mean(),
                                       n=int(g[col].notna().sum())))
    return pd.DataFrame(linhas)


MODELOS = [("lenet_sigmoid", "LeNet-sigmoide (E2)"), ("cnn", "CNN (E2 + E3 device)"),
           ("resnet18", "ResNet-18 (E2 + E3 silo)")]
COR_MET = {"grad": "#9aa0a6", "Δw": COR}


def fig_resumo(t, ordem):
    """Figura única do E4. Em cima: SSIM médio do IG x sensibilidade total normalizada, um ponto
    por configuração (E2 e E3, sem o ponto do E1), com o Spearman de cada versão. Embaixo:
    sensibilidade normalizada por camada/bloco, média sobre as mesmas configurações."""
    fig, axs = plt.subplots(2, len(MODELOS), figsize=(13, 7), layout="constrained")
    linhas = []
    for j, (arch, nome) in enumerate(MODELOS):
        f = t[(t["arch"] == arch) & (t["source"] != "e1")]
        if f.empty:
            continue
        cols = {m: f"{m}|total|norm" for m in METRICAS}
        c = f.groupby(["experimento", "estrato", "config"]).agg(
            ssim=("ssim", "mean"), **{m: (col, "mean") for m, col in cols.items()})
        ax = axs[0, j]
        for m, met in METRICAS.items():
            r, n = rho(c[m], c["ssim"])
            ax.scatter(c[m], c["ssim"], s=16, alpha=0.8, color=COR_MET[met],
                       label=f"{met}: ρ = {r:.2f}")
            linhas.append(dict(modelo=arch, metrica=met, camada="total", n=n, rho=r))
        ax.set_xscale("log")
        estilo(ax)
        ax.set_title(nome, fontsize=10)
        ax.set_xlabel("sensibilidade total normalizada", fontsize=9)
        ax.legend(frameon=False, fontsize=8)
        ax2 = axs[1, j]
        cams = [g for g in ordem[arch] if g != "total"]
        for m, met in METRICAS.items():
            ys = [f[f"{m}|{g}|norm"].mean() for g in cams]
            ax2.plot(cams, ys, "-o", markersize=5, linewidth=1.8, color=COR_MET[met], label=met)
        ax2.set_yscale("log")
        estilo(ax2)
        ax2.tick_params(axis="x", labelsize=8, rotation=30)
        ax2.set_xlabel("camada" if arch != "resnet18" else "bloco", fontsize=9)
        if j == 0:
            ax.set_ylabel("SSIM médio do IG")
            ax2.set_ylabel("sensibilidade normalizada\n(norma / √nº de parâmetros)")
            ax2.legend(frameon=False, fontsize=8)
    fig.text(0, -0.01, "Em cima: um ponto por configuração (E2 e E3); ρ de Spearman entre a "
             "sensibilidade e o SSIM. Embaixo: média sobre as mesmas configurações. "
             "grad = gradiente de um passo; Δw = atualização completa.",
             fontsize=8, color=MUTED, ha="left", va="top")
    return fig, pd.DataFrame(linhas)


def plot_camadas(c):
    modelos = list(dict.fromkeys(c["modelo"]))
    fig, axs = plt.subplots(1, len(modelos), figsize=(5 * len(modelos), 3.8), layout="constrained")
    for ax, arch in zip(np.atleast_1d(axs), modelos):
        g = c[(c["modelo"] == arch) & (c["camada"] != "total")]
        for (onde, met), h in g.groupby(["onde", "metrica"], sort=False):
            h = h.sort_values("posicao")
            ax.plot(h["camada"], h["sens_norm"], "-o", markersize=5, linewidth=1.6,
                    linestyle="-" if met == "Δw" else "--", label=f"{met} · {onde}")
        ax.set_yscale("log")
        estilo(ax)
        ax.set_title(arch, fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=30)
        ax.legend(frameon=False, fontsize=7)
    np.atleast_1d(axs)[0].set_ylabel("sensibilidade normalizada\n(norma / √nº de parâmetros)")
    fig.text(0, -0.02, "Média sobre todas as configurações IG de cada experimento. Linha cheia: "
             "Δw; tracejada: gradiente.", fontsize=8, color=MUTED, ha="left", va="top")
    return fig


COR_IDEAL, COR_REAL = "#3d4f8f", "#c3cae6"


def configs_camadas(t):
    """Configurações fixas do painel de camadas, por modelo: (rótulo, linhas de t).
    Idealizada = LFW, B=1, τ=1, rodada 0 (igual nos três modelos; na LeNet vem do E1).
    Realista = E3 sem DP, na rodada em que o IG mais vazou."""
    ideal = (t["estrato"] == "LFW") & (t["B"] == 1) & (t["tau"] == 1) & (t["round"] == 0)
    out = {"lenet_sigmoid": [], "cnn": [], "resnet18": []}
    for arch in out:
        out[arch].append(("idealizada", t[ideal & (t["arch"] == arch)]))
    for arch, perfil in [("cnn", "e3v_device"), ("resnet18", "e3v_silo")]:
        e3b = dict(experimento="E3", estrato=E3[perfil])
        r = rodada_pior(t, e3b)
        out[arch].append((f"realista, r = {r}", filtra(t, {**e3b, "sigma": SEM_DP, "round": r})))
    return out


def notacao(v):
    m, e = f"{v:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def fig_camadas_artigo(t, ordem):
    """Sensibilidade normalizada de Δw (norma / √nº de parâmetros) por camada, em valores
    absolutos e no mesmo eixo log nos três modelos, para configurações fixas: a idealizada
    (igual para todos) e, na CNN e na ResNet-18, a realista do E3 sem DP."""
    nomes = {"lenet_sigmoid": "LeNet", "cnn": "CNN", "resnet18": "ResNet-18"}
    cfgs = configs_camadas(t)
    alturas = [len(ordem[a]) - 1 for a in nomes]
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.4), sharex=True, layout="constrained",
                            gridspec_kw=dict(width_ratios=[1, 1, 1]))
    for ax, (arch, nome) in zip(axs, nomes.items()):
        cams = [g for g in ordem[arch] if g != "total"]
        series = cfgs[arch]
        h = 0.8 / len(series)
        for k, (rot, f) in enumerate(series):
            vals = [f[f"usens|{g}|norm"].mean() for g in cams]
            y = np.arange(len(cams)) + (k - (len(series) - 1) / 2) * h
            ideal = rot == "idealizada"
            ax.barh(y, vals, height=h * 0.92, color=COR_IDEAL if ideal else COR_REAL,
                    edgecolor=INK, linewidth=1.0, hatch=None if ideal else "////", zorder=3,
                    label=rot if arch == "cnn" else None)
            for yi, v in zip(y, vals):
                ax.text(v * 1.25, yi, notacao(v), va="center", ha="left", fontsize=15,
                        color=INK)
        ax.set_yticks(range(len(cams)), cams)
        ax.invert_yaxis()  # entrada em cima, saída embaixo
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 20)
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
        ax.tick_params(axis="both", labelsize=19, labelcolor=INK, color=INK)
        ax.grid(axis="x", color="#dddddd", linewidth=0.8, zorder=0)
        ax.grid(axis="y", visible=False)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        ax.set_title(nome, fontsize=23, pad=10)
    handles = [Rectangle((0, 0), 1, 1, facecolor=COR_IDEAL, edgecolor=INK),
               Rectangle((0, 0), 1, 1, facecolor=COR_REAL, edgecolor=INK, hatch="////")]
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.90))
    fig.legend(handles, ["idealizada (B = 1, τ = 1, r = 1)",
                         "realista sem DP (device r = 100, silo r = 30)"],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True,
               edgecolor=INK, fancybox=False, fontsize=18)
    fig.supxlabel("Sensibilidade normalizada de Δw (norma / √nº de parâmetros da camada)",
                  fontsize=20)
    return fig


SEQ_SENS = LinearSegmentedColormap.from_list(
    "sens", ["#fbf3e4", "#f6c88f", "#e3874f", "#b5475b", "#5e2a6e"])


def _fmt_s(v):
    return f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def fig_mapas_sens(t):
    """Mapas B × τ (r = 1) e B × r (τ = 1) da sensibilidade total normalizada de Δw (em 10^-3)
    da LeNet no E2, no mesmo arranjo dos mapas de SSIM. Cada célula é uma configuração (média
    dos alvos daquela configuração). Cor em escala log, uma escala por coluna."""
    from matplotlib.colors import LogNorm
    f = t[(t["arch"] == "lenet_sigmoid") & (t["experimento"] == "E2")]
    c = f.groupby(["estrato", "B", "tau", "round"])["usens|total|norm"].mean() * 1e3
    c = c.reset_index(name="S")
    grades = [("tau", c["round"] == 0, "τ", "B × τ (r = 1)"),
              ("round", c["tau"] == 1, "r", "B × r (τ = 1)")]
    fig, axs = plt.subplots(2, 2, figsize=(16, 10.5), layout="constrained")
    for j, (var, sel, xl, tit) in enumerate(grades):
        g = c[sel]
        norma = LogNorm(g["S"].min(), g["S"].max())
        for i, ds in enumerate(["LFW", "CIFAR-100"]):
            ax = axs[i, j]
            m = g[g["estrato"] == ds].pivot(index="B", columns=var, values="S")
            im = ax.imshow(m.to_numpy(), cmap=SEQ_SENS, norm=norma, aspect="auto")
            for (a, b), v in np.ndenumerate(m.to_numpy()):
                escuro = norma(v) > 0.6
                ax.text(b, a, _fmt_s(v), ha="center", va="center", fontsize=16,
                        fontweight="bold", color="white" if escuro else INK)
            cols = ["1" if (var == "round" and x == 0) else f"{x:g}" for x in m.columns]
            ax.set_xticks(range(len(cols)), cols)
            ax.set_yticks(range(len(m.index)), [f"{b:g}" for b in m.index])
            ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(m.index)), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.2)
            ax.grid(which="major", visible=False)
            ax.tick_params(which="both", length=0, labelsize=19, labelcolor=INK)
            for lado in ax.spines.values():
                lado.set_visible(False)
            if i == 0:
                ax.set_title(tit, fontsize=23, pad=12)
            if i == 1:
                ax.set_xlabel(xl, fontsize=22)
            if j == 0:
                ax.set_ylabel(f"{ds}\nB", fontsize=22)
        cb = fig.colorbar(im, ax=axs[:, j], shrink=0.8, aspect=30, pad=0.02)
        cb.set_label(r"Sensibilidade de Δw ($10^{-3}$)", fontsize=19)
        marcas = [2, 10, 100, 1000] if var == "tau" else [0.5, 1, 2, 5]
        cb.set_ticks(marcas, labels=[f"{v:g}" for v in marcas])
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=17, labelcolor=INK)
    return fig


CAMADAS_LENET = [("conv1", "#c9485b", "o"), ("conv2", "#ee8438", "s"),
                 ("conv3", "#8e4f9f", "^"), ("fc", "#4a5a9c", "D")]


def fig_camadas_regime(t):
    """LeNet, E2, regime de um passo local (τ = 1, r ≥ 5): SSIM médio do IG x sensibilidade
    normalizada de Δw de cada camada. Um ponto por configuração (B x r) e camada; mesmo eixo
    nos dois datasets. Mostra que todas as camadas ordenam as configurações como o SSIM, mas
    em patamares diferentes (a primeira convolução é sempre a mais sensível)."""
    f = t[(t["arch"] == "lenet_sigmoid") & (t["experimento"] == "E2") & (t["tau"] == 1)
          & (t["round"] > 0)]
    cols = [f"usens|{c}|norm" for c, _, _ in CAMADAS_LENET]
    c = f.groupby(["estrato", "B", "round"])[cols + ["ssim"]].mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.6), sharex=True, sharey=True,
                            layout="constrained")
    for ax, ds in zip(axs, ["LFW", "CIFAR-100"]):
        g = c[c["estrato"] == ds]
        estilo(ax)
        for (cam, cor, mk), col in zip(CAMADAS_LENET, cols):
            r = spearmanr(g[col], g["ssim"])[0]
            ax.scatter(g[col], g["ssim"], s=130, color=cor, marker=mk,
                       edgecolor=INK, linewidth=0.8, zorder=3, label=f"{cam} (ρ = {r:.2f})")
        ax.set_xscale("log")
        ax.set_title(ds, fontsize=24, pad=12)
        ax.tick_params(axis="both", labelsize=20)
        ax.legend(loc="lower right", frameon=True, edgecolor=INK, fancybox=False, fontsize=17,
                  handletextpad=0.3, borderpad=0.4)
        if ds == "LFW":
            ax.set_ylabel("SSIM médio do IG", fontsize=23)
    fig.supxlabel("Sensibilidade normalizada de Δw da camada (escala log)", fontsize=21)
    return fig


BARRAS_RODADA = ["#f2c14e", "#ee8438", "#c9485b", "#8e4f9f", "#4a5a9c"]  # como no e3v_ataque
TEXTURAS_RODADA = ["", "////", "\\\\\\\\", "xxxx", "...."]


def fig_perfis_e3(t, ordem):
    """Perfis realistas do E3, sem DP: sensibilidade normalizada de Δw por camada, uma barra
    por rodada atacada (mesmas cores e texturas da figura e3v_ataque). Sem agregação."""
    paineis = [("cnn", E3["e3v_device"], "CNN · device"),
               ("resnet18", E3["e3v_silo"], "ResNet-18 · silo")]
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    fig, axs = plt.subplots(1, 2, figsize=(17, 6.8), layout="constrained",
                            gridspec_kw=dict(width_ratios=[4, 6]))
    for ax, (arch, est, titulo) in zip(axs, paineis):
        cams = [g for g in ordem[arch] if g != "total"]
        f = t[(t["estrato"] == est) & (t["sigma"] == SEM_DP)]
        c = f.groupby("round")[[f"usens|{g}|norm" for g in cams]].mean()
        estilo(ax)
        larg = 0.8 / len(c)
        for k, (r, linha) in enumerate(c.iterrows()):
            pos = np.arange(len(cams)) + (k - (len(c) - 1) / 2) * larg
            ax.bar(pos, linha.to_numpy(), width=larg, color=BARRAS_RODADA[k],
                   hatch=TEXTURAS_RODADA[k], edgecolor=INK, linewidth=0.8, zorder=3,
                   label=f"r = {r}")
        ax.set_ylim(0, 1.25 * c.to_numpy().max())  # escala linear; folga para a legenda
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}".rstrip("0")
                                                   .rstrip(".") if v else "0"))
        ax.set_xticks(range(len(cams)), cams)
        ax.set_xlim(-0.55, len(cams) - 0.45)
        ax.tick_params(axis="both", labelsize=20)
        ax.set_title(titulo, fontsize=23, pad=12)
        ax.legend(loc="upper right", ncol=len(c), frameon=True, edgecolor=INK, fancybox=False,
                  fontsize=15, columnspacing=0.8, handlelength=1.4, handletextpad=0.4)
    axs[0].set_ylabel("Sensibilidade normalizada de Δw", fontsize=21)
    return fig


def _num(v, casas=None):
    if pd.isna(v):
        return "--"
    txt = f"{v:.{casas}f}" if casas is not None else f"{v:.3g}"
    return txt.replace(".", "{,}")


def _rho_txt(x, y):
    return _num(spearmanr(x, y)[0], 2)


def _resumo_cfg(f, cams, chaves):
    """Uma linha por configuração: SSIM médio do IG, mediana (entre trials) da sensibilidade
    normalizada total e de cada camada, e a camada mais sensível (pela mediana)."""
    cols = [f"usens|{g}|norm" for g in cams]
    c = f.groupby(chaves).agg(ssim=("ssim", "mean"), S=("usens|total|norm", "median"),
                              **{g: (col, "median") for g, col in zip(cams, cols)})
    c["top"] = c[cams].idxmax(axis=1)
    return c


def tabela_completa(t, ordem):
    """Tabelas LaTeX com todas as configurações do E2 (LeNet, LFW e CIFAR-100 lado a lado) e
    do E3 (CNN e ResNet-18): SSIM, sensibilidade total e camada mais sensível; ρ de Spearman
    (sensibilidade x SSIM) ao fim de cada bloco. Grava results/e4_tabela_e2.tex e _e3.tex."""
    cams = [g for g in ordem["lenet_sigmoid"] if g != "total"]
    f = t[(t["arch"] == "lenet_sigmoid") & (t["experimento"] == "E2")]
    por_ds = {ds: _resumo_cfg(f[f["estrato"] == ds], cams, ["B", "tau", "round"])
              for ds in ["LFW", "CIFAR-100"]}
    blocos = [("Um passo local ($\\tau = 1$), $r \\geq 5$",
               lambda i: (i[1] == 1) & (i[2] > 0)),
              ("Um passo local ($\\tau = 1$), $r = 1$ (modelo inicializado)",
               lambda i: (i[1] == 1) & (i[2] == 0)),
              ("Múltiplos passos locais ($\\tau > 1$), $r = 1$",
               lambda i: (i[1] > 1) & (i[2] == 0))]
    L = ["\\begin{longtable}{rrr|rrl|rrl}",
         "\\caption{Todas as configurações do IG no segundo experimento (LeNet adaptada): "
         "SSIM médio, sensibilidade normalizada total de $\\Delta w$ ($S$, mediana entre as "
         "repetições) e camada mais sensível. Ao fim de cada bloco, a correlação de Spearman "
         "($\\rho$) entre $S$ e o SSIM. $^\\dagger$Configuração do primeiro experimento.}"
         "\\label{tab:e4_e2}\\\\",
         "\\toprule",
         " & & & \\multicolumn{3}{c|}{\\textbf{LFW}} & \\multicolumn{3}{c}{\\textbf{CIFAR-100}} \\\\",
         "$B$ & $\\tau$ & $r$ & SSIM & $S$ & Camada & SSIM & $S$ & Camada \\\\",
         "\\midrule\\endhead", "\\bottomrule\\endfoot"]
    indices = por_ds["LFW"].index
    for k, (nome, sel) in enumerate(blocos):
        idx = [i for i in indices if sel(i)]
        idx.sort(key=lambda i: (i[0], i[1], i[2]) if k != 2 else (i[0], i[1]))
        L.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{nome}}}}} \\\\")
        for i in idx:
            B, tau, r = i
            marca = "$^\\dagger$" if (B == 1 and tau == 1 and r == 0) else ""
            cel = []
            for ds in ["LFW", "CIFAR-100"]:
                linha = por_ds[ds].loc[i]
                cel += [_num(linha["ssim"], 2), _num(linha["S"]), linha["top"]]
            L.append(f"{B:g}{marca} & {tau:g} & {r + 1 if r == 0 else r:g} & " + " & ".join(cel) + " \\\\")
        if len(idx) > 2:
            rhos = [_rho_txt(por_ds[ds].loc[idx, "S"], por_ds[ds].loc[idx, "ssim"])
                    for ds in ["LFW", "CIFAR-100"]]
            L.append(f"\\multicolumn{{3}}{{r|}}{{$\\rho$}} & \\multicolumn{{3}}{{c|}}{{{rhos[0]}}}"
                     f" & \\multicolumn{{3}}{{c}}{{{rhos[1]}}} \\\\")
        L.append("\\midrule")
    L[-1] = ""
    L.append("\\end{longtable}")
    with open(f"{RES}/e4_tabela_e2.tex", "w") as fh:
        fh.write("\n".join(L) + "\n")

    L = ["\\begin{longtable}{lrr|rrl}",
         "\\caption{Todas as configurações do IG no terceiro experimento: SSIM médio, "
         "sensibilidade normalizada total de $\\Delta w$ ($S$) e camada mais sensível. Ao fim "
         "de cada perfil, a correlação de Spearman ($\\rho$) entre $S$ e o SSIM.}"
         "\\label{tab:e4_e3}\\\\",
         "\\toprule",
         "Perfil & $\\sigma$ & $r$ & SSIM & $S$ & Camada \\\\",
         "\\midrule\\endhead", "\\bottomrule\\endfoot"]
    for arch, perfil, nome in [("cnn", "e3v_device", "CNN (\\textit{device}, $B = 16$, $\\tau = 4$)"),
                               ("resnet18", "e3v_silo", "ResNet-18 (\\textit{silo}, $B = 32$, $\\tau = 20$)")]:
        cams_a = [g for g in ordem[arch] if g != "total"]
        c = _resumo_cfg(t[t["estrato"] == E3[perfil]], cams_a, ["sigma", "round"])
        L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{nome}}}}} \\\\")
        for (sg, r), linha in c.iterrows():
            rs = "sem DP" if sg == SEM_DP else ("só clipping" if sg == 0 else _num(sg))
            L.append(f" & {rs} & {r:g} & {_num(linha['ssim'], 2)} & {_num(linha['S'])} & "
                     f"{linha['top']} \\\\")
        L.append(f"\\multicolumn{{3}}{{r|}}{{$\\rho$}} & \\multicolumn{{3}}{{c}}"
                 f"{{{_rho_txt(c['S'], c['ssim'])}}} \\\\")
        L.append("\\midrule")
    L[-1] = ""
    L.append("\\end{longtable}")
    with open(f"{RES}/e4_tabela_e3.tex", "w") as fh:
        fh.write("\n".join(L) + "\n")


COR_B = {1: "#f2c14e", 4: "#ee8438", 8: "#c9485b", 16: "#8e4f9f", 32: "#4a5a9c"}
MARCA_B = {1: "o", 4: "s", 8: "^", 16: "D", 32: "v"}


def fig_regimes(t, ordem):
    """Todas as configurações do IG no E2 (LeNet): SSIM médio x sensibilidade normalizada
    total (mediana entre repetições), eixos lineares. Colunas: um passo local (τ = 1; linhas
    ligam as rodadas r = 5..30 de cada B; r = 1 em marcador vazado) e múltiplos passos
    (τ > 1, r = 1; linhas ligam τ = 2..20 de cada B). Linhas: LFW e CIFAR-100."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    cams = [g for g in ordem["lenet_sigmoid"] if g != "total"]
    f = t[(t["arch"] == "lenet_sigmoid") & (t["experimento"] == "E2")]
    fig, axs = plt.subplots(2, 2, figsize=(16, 11.5), sharex=True, sharey=True,
                            layout="constrained")
    fmt = FuncFormatter(lambda v, _: f"{v:.4f}".rstrip("0").rstrip("."))
    for i, ds in enumerate(["LFW", "CIFAR-100"]):
        c = _resumo_cfg(f[f["estrato"] == ds], cams, ["B", "tau", "round"]).reset_index()
        um = c[(c["tau"] == 1) & (c["round"] > 0)]
        ini = c[(c["tau"] == 1) & (c["round"] == 0)]
        mult = c[(c["tau"] > 1) & (c["round"] == 0)]
        for j, (dados, var, extra) in enumerate([(um, "round", ini), (mult, "tau", None)]):
            ax = axs[i, j]
            estilo(ax)
            for B, g in dados.groupby("B"):
                g = g.sort_values(var)
                ax.plot(g["S"], g["ssim"], color=COR_B[B], marker=MARCA_B[B], markersize=11,
                        linewidth=2.2, markeredgecolor=INK, markeredgewidth=0.8, zorder=3)
            if extra is not None:
                for _, r in extra.iterrows():
                    ax.plot(r["S"], r["ssim"], marker=MARCA_B[r["B"]], markersize=11,
                            markerfacecolor="white", markeredgecolor=COR_B[r["B"]],
                            markeredgewidth=2.2, linestyle="none", zorder=3)
            rho = spearmanr(dados["S"], dados["ssim"])[0]
            txt = f"ρ = {rho:.2f}"
            if extra is not None:
                txt = (f"ρ (r ≥ 5) = {rho:.2f}\nρ (r = 1) = "
                       f"{spearmanr(extra['S'], extra['ssim'])[0]:.2f}")
            ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=18, color=INK,
                    bbox=dict(facecolor="white", edgecolor=INK, boxstyle="square,pad=0.35"))
            ax.set_xscale("log")
            ax.set_xlim(2e-4, 1)
            ax.set_ylim(0, 0.7)
            ax.set_xticks([0.001, 0.01, 0.1, 1])
            ax.xaxis.set_major_formatter(fmt)
            ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            ax.tick_params(axis="both", labelsize=17)
            if i == 0:
                ax.set_title(["Um passo local (τ = 1)", "Múltiplos passos (τ > 1, r = 1)"][j],
                             fontsize=22, pad=12)
            if j == 0:
                ax.set_ylabel(f"{ds}\nSSIM médio do IG", fontsize=20)
    for ax in axs[1]:
        ax.set_xlabel("Sensibilidade normalizada total de Δw (escala log)", fontsize=20)
    alca = [Line2D([], [], color=COR_B[B], marker=MARCA_B[B], markersize=11, linewidth=2.2,
                   markeredgecolor=INK) for B in COR_B]
    alca.append(Line2D([], [], marker="o", markersize=11, markerfacecolor="white",
                       markeredgecolor=INK, markeredgewidth=2.0, linestyle="none"))
    rot = [f"B = {B}" for B in COR_B] + ["r = 1 (τ = 1)"]
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.93))
    fig.legend(alca, rot, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=True,
               edgecolor=INK, fancybox=False, fontsize=17, columnspacing=1.0)
    return fig


def filtra(t, f):
    m = pd.Series(True, index=t.index)
    for k, v in f.items():
        m &= t[k] == v
    return t[m]


def eixo(t, base, var, fmt="{:g}"):
    """Categorias de uma variável de controle: um valor por config existente."""
    valores = sorted(filtra(t, base)[var].dropna().unique())
    return [(fmt(v) if callable(fmt) else fmt.format(v), {**base, var: v}) for v in valores]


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
        e3b = dict(experimento="E3", estrato=E3[perfil])
        ideal = dict(experimento="E2", estrato="LFW", arch=arch, B=1, tau=1, round=0)
        r1 = min(filtra(t, e3b)["round"])   # primeira rodada atacada no E3
        rp = rodada_pior(t, e3b)            # rodada de maior vazamento sem DP
        return ("", [(f"idealizado → realista (sem DP)",
                      [("E2\nB=1, τ=1, r=0", ideal),
                       (f"{rotulo}\nr={r1}", {**e3b, "round": r1, "sigma": SEM_DP})],
                      False, "configuração"),
                     (f"varia σ (E3, rodada {rp})", eixo(t, {**e3b, "round": rp}, "sigma", rot_sigma),
                      True, "σ"),
                     ("varia rodada (E3, sem DP)", eixo(t, {**e3b, "sigma": SEM_DP}, "round"), True,
                      "rodada")])
    return {"lenet": ("lenet_sigmoid", "LeNet-sigmoide · E2", [e2_lenet("LFW"), e2_lenet("CIFAR-100")]),
            "cnn": ("cnn", "CNN · E2 (idealizado) e E3 device (B=16, τ=4), LFW",
                    [realista("cnn", "e3v_device", "E3 device\nB=16, τ=4")]),
            "resnet18": ("resnet18", "ResNet-18 · E2 (idealizado) e E3 silo (B=32, τ=20), LFW",
                         [realista("resnet18", "e3v_silo", "E3 silo\nB=32, τ=20")])}


def main():
    t = por_trial(pd.concat([e2(), e3()], ignore_index=True))
    t["n_classes"] = np.where(t["estrato"] == "CIFAR-100", 100, 62)  # o resto é LFW
    ordem = grupos(t)
    os.makedirs(FIGS, exist_ok=True)
    corr = []
    for nome, (arch, titulo, blocos) in specs(t).items():
        corr += corr_todas(t, arch, [(m, g) for m in METRICAS for g in ordem[arch]])
        fig = plot_modelo(t, ordem, arch, titulo, blocos, corr)
        for ext in ["pdf", "png"]:
            fig.savefig(f"{FIGS}/e4_{nome}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    fig, resumo = fig_resumo(t, ordem)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{FIGS}/e4_resumo.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    resumo.to_csv(f"{RES}/e4_resumo.csv", index=False)
    print("Figura única: Spearman ρ (sensibilidade total normalizada x SSIM do IG) por modelo:")
    print(resumo.round(2).to_string(index=False), "\n")
    cam = camadas(t, ordem)
    cam.to_csv(f"{RES}/e4_camadas.csv", index=False)
    fig = plot_camadas(cam)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{FIGS}/e4_camadas.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    tabela_completa(t, ordem)
    fig = fig_regimes(t, ordem)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{FIGS}/e4_regimes.{ext}", dpi=200, bbox_inches="tight",
                    facecolor=SURFACE)
    fig = fig_perfis_e3(t, ordem)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{FIGS}/e4_perfis_e3.{ext}", dpi=200, bbox_inches="tight",
                    facecolor=SURFACE)
    fig = fig_camadas_regime(t)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{FIGS}/e4_camadas_regime.{ext}", dpi=200, bbox_inches="tight",
                    facecolor=SURFACE)
    fig = fig_mapas_sens(t)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{FIGS}/e4_mapas_sens.{ext}", dpi=200, bbox_inches="tight",
                    facecolor=SURFACE)
    fig = fig_camadas_artigo(t, ordem)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{FIGS}/e4_camadas_artigo.{ext}", dpi=200, bbox_inches="tight",
                    facecolor=SURFACE)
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
