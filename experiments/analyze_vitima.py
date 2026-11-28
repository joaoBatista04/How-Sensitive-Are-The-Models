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

from analyze import AZUIS, FIGS, MUTED, RES, SURFACE, estilo, plt, thresholds

PERFIS = {"resnet18": "Silo · ResNet-18", "cnn": "Device · CNN"}
SIGMAS = [-1.0, 0.0, 0.01, 0.1, 1.0]
ROTULO = {-1.0: "sem DP", 0.0: "só clipping"}
COR = {-1.0: "#eb6834", 0.0: "#86b6ef", 0.01: "#3987e5", 0.1: "#1c5cab", 1.0: "#0d366b"}
JANELA = {"resnet18": 1, "cnn": 25}  # média móvel só para a figura (device oscila)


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
    fig, axs = plt.subplots(2, len(PERFIS), figsize=(12, 7), sharex="col", layout="constrained")
    for j, (arch, nome) in enumerate(PERFIS.items()):
        g_arch = acc[acc["arch"] == arch]
        for i, (col, ylab) in enumerate([("test_acc_vitima", "acurácia na distribuição\n"
                                          "de classes da vítima"),
                                         ("test_acc", "acurácia global")]):
            ax = axs[i, j]
            for s in SIGMAS:
                g = g_arch[g_arch["sigma"] == s]
                if len(g):
                    ax.plot(g["round"], g[col].rolling(JANELA[arch], 1).mean(), color=COR[s],
                            linewidth=2 if s == -1 else 1.6, label=rotulo(s))
            estilo(ax)
            if i == 0:
                c = g_arch["max_grad_norm"].max()
                ax.set_title(f"{nome}" + (f" · C = {c:.3g}" if pd.notna(c) else ""), fontsize=10)
            if i == 1:
                ax.set_xlabel("rodada")
            if j == 0:
                ax.set_ylabel(ylab)
    axs[0, -1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0, -0.01, "Só a vítima aplica o DP-SGD; os outros clientes treinam sem DP. "
             "Device: média móvel de 25 rodadas.", fontsize=8, color=MUTED, ha="left", va="top")
    return fig


def fig_ataque(s, thr):
    paineis = [("ssim", "SSIM médio do IG"), ("usens_total", "sensibilidade de Δw (total)")]
    fig, axs = plt.subplots(len(paineis), len(PERFIS), figsize=(12, 7), sharex=True,
                            layout="constrained")
    xs = {sg: k for k, sg in enumerate(SIGMAS)}
    for j, (arch, nome) in enumerate(PERFIS.items()):
        g_arch = s[s["arch"] == arch]
        rodadas = sorted(g_arch["round"].unique())
        cores = AZUIS(np.linspace(0.35, 1, max(1, len(rodadas))))
        for i, (col, ylab) in enumerate(paineis):
            ax = axs[i, j]
            if col not in g_arch:
                continue
            for r, cor in zip(rodadas, cores):
                g = g_arch[g_arch["round"] == r].sort_values("sigma")
                ax.plot([xs[v] for v in g["sigma"]], g[col], "-o", color=cor, linewidth=1.8,
                        markersize=5, label=f"rodada {r}")
            if col == "ssim":
                ax.axhline(thr, color=MUTED, linestyle=":", linewidth=1)
                ax.set_title(nome, fontsize=10)
            else:
                ax.set_yscale("log")
            estilo(ax)
            ax.set_xticks(range(len(SIGMAS)), [rotulo(v) for v in SIGMAS], fontsize=8)
            if j == 0:
                ax.set_ylabel(ylab)
        axs[0, j].legend(frameon=False, fontsize=8)
    fig.text(0, -0.01, f"Linha pontilhada: limiar de sucesso do E1 no LFW ({thr:.3f}). "
             "Com DP, a sensibilidade de Δw mede o DP-SGD sem o ruído.",
             fontsize=8, color=MUTED, ha="left", va="top")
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
