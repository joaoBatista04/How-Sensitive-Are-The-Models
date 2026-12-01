"""Análise do cenário "só a vítima se defende" (E3v): eixo de ruído sigma, silo e device.

Uso:  .venv/bin/python experiments/analyze_vitima.py

Lê results/fl_acc_vitima*.csv (acurácia por rodada dos treinos dos fl_*_vitima.yaml),
results/e3v_silo_*.csv / results/e3v_device_*.csv (IG nas rodadas-chave, com sensibilidade) e
results/e1.csv (limiar de sucesso). Grava:
  results/e3v_summary.csv              uma linha por perfil x sigma x rodada atacada
  results/figs/e3v_acuracia.{pdf,png}  acurácia na distribuição da vítima e global, por rodada
  results/figs/e3v_ataque.{pdf,png}    SSIM do IG e sensibilidade (Δw) por sigma, uma linha por rodada

sigma = -1 é a linha de base sem DP; sigma = 0 é só clipping. Acurácia final = média das
últimas 10% das rodadas (no device ela oscila muito entre rodadas).
"""
import glob
import os

import numpy as np
import pandas as pd

from matplotlib.patches import Patch

from analyze import FIGS, INK, LIMIAR, MUTED, RES, SURFACE, estilo, plt, thresholds

PERFIS = {"resnet18": "Silo · ResNet-18", "cnn": "Device · CNN"}
SIGMAS = [-1.0, 0.0, 0.01, 0.1, 1.0]
ROTULO = {-1.0: "sem DP", 0.0: "só clipping"}
COR = {-1.0: "#000000", 0.0: "#f0b429", 0.01: "#d1495b", 0.1: "#7a4fa3", 1.0: "#2a6f97"}
ESTILO_LINHA = {-1.0: (0, (6, 3)), 0.0: "-", 0.01: "-", 0.1: "-", 1.0: "-"}  # sem DP = referência
MARCADOR = {-1.0: "o", 0.0: "s", 0.01: "^", 0.1: "D", 1.0: "v"}  # redundância p/ impressão P&B
BARRAS = ["#f2c14e", "#ee8438", "#c9485b", "#8e4f9f", "#4a5a9c"]  # rodadas, em ordem crescente
TEXTURAS = ["", "////", "\\\\\\\\", "xxxx", "...."]  # uma por rodada
ROTULO_CURTO = {-1.0: "sem DP", 0.0: "só clip."}
JANELA = {"resnet18": 5, "cnn": 25}  # média móvel só para a figura (device oscila)


def rotulo(s):
    return ROTULO.get(s, f"σ = {s:g}")


def sigma_col(d):
    d["sigma"] = d["dp_sigma"].fillna(-1.0).astype(float)
    return d


def load_acc():
    arqs = glob.glob(f"{RES}/fl_acc_vitima*.csv")
    if not arqs:
        raise SystemExit(f"nenhum {RES}/fl_acc_vitima*.csv: rode os treinos primeiro")
    a = pd.concat([pd.read_csv(f) for f in arqs], ignore_index=True)
    a = sigma_col(a[a["dp_scope"] == "victim"].copy())
    return a.drop_duplicates(["arch", "sigma", "round"], keep="last").sort_values("round")


def load_ataques():
    arqs = glob.glob(f"{RES}/e3v_silo_*.csv") + glob.glob(f"{RES}/e3v_device_*.csv")
    if not arqs:
        return pd.DataFrame(columns=["arch", "sigma", "round", "ssim"])
    d = pd.concat([pd.read_csv(f) for f in arqs], ignore_index=True)
    return sigma_col(d.drop_duplicates(["trial_id", "image_idx"]))


def resumo(acc, atq, thr):
    finais = []
    for (arch, s), g in acc.groupby(["arch", "sigma"]):
        fim = g.tail(max(1, len(g) // 10))
        finais.append(dict(arch=arch, sigma=s, C=g["max_grad_norm"].max(),
                           acc_final=fim["test_acc"].mean(),
                           acc_vitima_final=fim["test_acc_vitima"].mean(),
                           frac_cortada=g["frac_cortada"].mean() if "frac_cortada" in g else np.nan,
                           norma_mediana=g["norma_mediana"].median() if "norma_mediana" in g
                           else np.nan))
    f = pd.DataFrame(finais)
    base = f[f["sigma"] == -1].set_index("arch")
    f["queda_acc_pp"] = 100 * (f["arch"].map(base["acc_final"]) - f["acc_final"])
    f["queda_vitima_pp"] = 100 * (f["arch"].map(base["acc_vitima_final"]) - f["acc_vitima_final"])
    if atq.empty:
        return f
    atq = atq.assign(sucesso=atq["ssim"] > thr)
    agg = dict(ssim=("ssim", "mean"), sucesso=("sucesso", "mean"), n=("ssim", "size"))
    for col in ("sens_total", "usens_total", "dp_epsilon_round"):
        if col in atq:
            agg[col] = (col, "first")
    a = atq.groupby(["arch", "sigma", "round"]).agg(**agg).reset_index()
    return a.merge(f, on=["arch", "sigma"], how="left")


def fig_acuracia(acc):
    """Acurácia de teste por rodada, uma curva por sigma. Mesmo eixo y (0 a 0,75) nos quatro
    painéis. Curvas suavizadas por média móvel (silo: 5 rodadas; device: 25); a linha sem DP é a
    referência (tracejada); poucos marcadores, escalonados, para leitura em preto e branco."""
    fig, axs = plt.subplots(2, len(PERFIS), figsize=(17, 10.5), sharey=True, sharex="col",
                            layout="constrained")
    xticks = {"resnet18": range(0, 51, 10), "cnn": range(0, 501, 100)}
    linhas = [("test_acc_vitima", "Teste do modelo global\nnas classes do\ncliente atacado"),
              ("test_acc", "Teste do modelo global\nem todas as classes")]
    for j, (arch, nome) in enumerate(PERFIS.items()):
        g_arch = acc[acc["arch"] == arch]
        for i, (col, ylab) in enumerate(linhas):
            ax = axs[i, j]
            estilo(ax)
            for k, s in enumerate(SIGMAS):
                g = g_arch[g_arch["sigma"] == s]
                if not len(g):
                    continue
                passo = max(1, len(g) // 6)
                ax.plot(g["round"], g[col].rolling(JANELA[arch], 1).mean(), color=COR[s],
                        linestyle=ESTILO_LINHA[s], linewidth=3.4, label=rotulo(s), zorder=3 + k,
                        marker=MARCADOR[s], markersize=12, markeredgecolor="white",
                        markeredgewidth=1.0, markevery=(k * passo // len(SIGMAS), passo))
            ax.set_ylim(0, 0.75)
            ax.set_yticks(np.arange(0, 0.71, 0.1))
            ax.set_xticks(list(xticks[arch]))
            ax.tick_params(axis="both", labelsize=22)
            if i == 0:
                c = g_arch["max_grad_norm"].max()
                ax.set_title(nome + (f" · C = {c:g}" if pd.notna(c) else ""), pad=14,
                             fontsize=25)
            if i == 1:
                ax.set_xlabel("Rodada", fontsize=25)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=21, labelpad=26)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.92))  # reserva o topo para a legenda
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(SIGMAS),
               frameon=True, edgecolor=INK, fancybox=False, fontsize=19, columnspacing=1.2,
               handlelength=3.0)
    return fig


def fig_ataque(s, thr):
    """SSIM médio do IG por sigma, em barras agrupadas por rodada (mesmo estilo do E2)."""
    fig, axs = plt.subplots(1, len(PERFIS), figsize=(17, 7), sharey=True, layout="constrained")
    for j, (arch, nome) in enumerate(PERFIS.items()):
        ax = axs[j]
        estilo(ax)
        g_arch = s[s["arch"] == arch]
        rodadas = sorted(g_arch["round"].unique())
        cores = BARRAS[:len(rodadas)] if len(rodadas) <= len(BARRAS) else BARRAS
        larg = 0.8 / max(1, len(rodadas))
        ax.axhline(thr, color=LIMIAR, linestyle=(0, (4, 3)), linewidth=1.4, zorder=4)
        for k, (r, cor) in enumerate(zip(rodadas, cores)):
            tex = TEXTURAS[k % len(TEXTURAS)]
            g = g_arch[g_arch["round"] == r].set_index("sigma")
            for x, sg in enumerate(SIGMAS):
                if sg in g.index:
                    pos = x + (k - (len(rodadas) - 1) / 2) * larg
                    ax.bar(pos, g.loc[sg, "ssim"], width=larg, color=cor, edgecolor=INK,
                           hatch=tex, linewidth=0.8, zorder=3, label=f"r = {r}" if x == 0 else None)
        ax.set_xticks(range(len(SIGMAS)), [ROTULO_CURTO.get(v, f"{v:g}") for v in SIGMAS])
        ax.set_xlim(-0.55, len(SIGMAS) - 0.45)
        ax.set_ylim(0, 0.75)
        ax.set_title(nome, pad=14, fontsize=25)
        ax.set_xlabel("σ", fontsize=26)
        ax.tick_params(axis="both", labelsize=23)
        ax.text(len(SIGMAS) - 0.5, thr + 0.012, f"limiar ({thr:.2f})", ha="right", va="bottom",
                fontsize=17, color=LIMIAR)
        ax.legend(loc="upper center", ncol=3, frameon=True, edgecolor=INK, fancybox=False,
                  fontsize=16, columnspacing=1.0, handlelength=1.2)
        if j == 0:
            ax.set_ylabel("SSIM médio do IG", fontsize=25)
    return fig


def main():
    thr = thresholds(pd.read_csv(f"{RES}/e1.csv"))["lfw"]
    acc, atq = load_acc(), load_ataques()
    s = resumo(acc, atq, thr)
    s.to_csv(f"{RES}/e3v_summary.csv", index=False)
    os.makedirs(FIGS, exist_ok=True)
    figs = [("e3v_acuracia", fig_acuracia(acc))]
    if "ssim" in s:
        figs.append(("e3v_ataque", fig_ataque(s, thr)))
    for nome, fig in figs:
        for ext in ["pdf", "png"]:
            fig.savefig(f"{FIGS}/{nome}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    pd.set_option("display.width", 220)
    cols = [c for c in ["arch", "sigma", "round", "C", "ssim", "sucesso", "n", "sens_total",
                        "usens_total", "acc_final", "acc_vitima_final", "queda_acc_pp",
                        "queda_vitima_pp", "frac_cortada", "norma_mediana", "dp_epsilon_round"]
            if c in s]
    print("sigma = -1: sem DP; sigma = 0: só clipping\n")
    print(s[cols].round(4).to_string(index=False))
    print(f"\nTabela em {RES}/e3v_summary.csv; figuras em {FIGS}/e3v_*")


if __name__ == "__main__":
    main()
