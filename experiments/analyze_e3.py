"""Análise do E3: perfis realistas (silo e device), com e sem DP.

Uso:  .venv/bin/python experiments/analyze_e3.py

Lê results/e3_silo_*.csv, results/e3_device_*.csv, results/e1.csv (limiar de sucesso e SSIM das
baselines de acaso) e a acurácia do FL (results/fl_accuracy.csv e fl_accuracy_device.csv).
Grava:
  results/e3_summary.csv  uma linha por perfil x ataque x sigma x rodada
  results/e3_safe.csv     o menor ruído "seguro" (SSIM médio <= 0,4) por perfil, ataque e rodada
  results/figs/e3_ruido.{pdf,png}     IG: SSIM x sigma na rodada 0 (varredura densa), com o epsilon
  results/figs/e3_rodadas.{pdf,png}   IG: mapa de calor sigma x rodada, um por perfil
  results/figs/e3_priv_util.{pdf,png} por sigma: pior caso do IG (em cima) e acurácia final (embaixo)

"Seguro" (decisão do João): SSIM médio do ataque <= 0,4. Sigma = 0 é o caso sem DP.
Cor = perfil em todas as figuras. O iDLG fica só nas tabelas: com B>1 a regra de rótulo repete
um rótulo só, e ele fica em SSIM ~0,01 em todas as configs (falha por construção, como no E2).
"""
import glob
import itertools
import os

import numpy as np
import pandas as pd
import yaml

from analyze import AZUIS, FIGS, INK, MUTED, RES, SURFACE, estilo, plt, thresholds, wilson_ci

SEGURO = 0.4
PERFIS = {"e3_silo": ("Silo · ResNet-18 (B=32, τ=20)", "resnet18", "configs/e3_silo.yaml"),
          "e3_device": ("Device · CNN (B=16, τ=4)", "cnn", "configs/e3_device.yaml")}
ATAQUES = {"ig": ("IG", "#eb6834"), "idlg": ("iDLG", "#2a78d6")}
SIGMAS = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 5]   # 0 = sem DP
RODADAS = {"e3_silo": [0, 5, 10, 15, 30, 50],            # FL com 50 rodadas
           "e3_device": [0, 50, 100, 150, 300, 500]}     # FL com 500 rodadas
CHAVES = ["experiment", "attack", "sigma", "round"]
SIGMAS_FL = [0, 0.001, 0.003, 0.01, 0.1, 1]               # níveis com treino FL (grade grossa)
COR_PERFIL = {"e3_silo": "#1c5cab", "e3_device": "#eb6834"}  # cor = perfil em todas as figuras
CURTO = {"e3_silo": "Silo (ResNet-18)", "e3_device": "Device (CNN)"}
YMAX = 0.45  # os dados vão até ~0,3; o limiar de 0,4 fica visível no topo


def load():
    arquivos = glob.glob(f"{RES}/e3_silo_*.csv") + glob.glob(f"{RES}/e3_device_*.csv")
    d = pd.concat([pd.read_csv(f) for f in arquivos], ignore_index=True)
    d = d.drop_duplicates(["trial_id", "image_idx"])
    d["sigma"] = d["dp_sigma"].fillna(0.0)
    e1 = pd.read_csv(f"{RES}/e1.csv")
    thr = thresholds(e1)["lfw"]
    d["success"] = d["ssim"] > thr
    acaso = e1[(e1["dataset"] == "lfw") & e1["attack"].str.startswith("chance_")]
    return d, thr, acaso.groupby("attack")["ssim"].mean().to_dict()


def load_accuracy():
    """Acurácia de teste do FL por (arquitetura, sigma, rodada). A CNN treinou na 5060
    (fl_accuracy_device.csv), que prevalece sobre um treino antigo dela no outro CSV."""
    partes = [pd.read_csv(f) for f in [f"{RES}/fl_accuracy.csv", f"{RES}/fl_accuracy_device.csv"]
              if os.path.exists(f)]
    acc = pd.concat(partes, ignore_index=True)
    if "dp_sigma" not in acc:
        acc["dp_sigma"] = np.nan
    acc = acc[(acc["dataset"] == "lfw") & acc["arch"].isin(["cnn", "resnet18"])
              & acc["dp_epsilon"].isna()].copy()
    acc["sigma"] = acc["dp_sigma"].fillna(0.0)
    return acc.drop_duplicates(["arch", "sigma", "round"], keep="last")


def summarize(d, acc):
    linhas = []
    for chave, g in d.groupby(CHAVES):
        lo, hi = wilson_ci(int(g["success"].sum()), len(g))
        meia = 1.96 * g["ssim"].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
        primeira = g.iloc[0]
        linhas.append(dict(
            zip(CHAVES, chave), arch=primeira["arch"], n=len(g),
            ssim=g["ssim"].mean(), ssim_lo=g["ssim"].mean() - meia, ssim_hi=g["ssim"].mean() + meia,
            lpips=g["lpips"].mean(), psnr=g["psnr"].mean(),
            success=g["success"].mean(), success_lo=lo, success_hi=hi,
            label_acc=g["label_correct"].mean(),
            epsilon=primeira.get("dp_epsilon_total", np.nan),
            epsilon_round=primeira.get("dp_epsilon_round", np.nan),
            time_s=g.groupby("trial_id")["time_s"].first().mean()))
    s = pd.DataFrame(linhas)
    s["seguro"] = s["ssim"] <= SEGURO
    # rodada final de cada arquitetura (50 no silo, 500 no device)
    final = acc[acc["round"] == acc.groupby("arch")["round"].transform("max")]
    final = final[["arch", "sigma", "test_acc"]]
    return s.merge(final.rename(columns={"test_acc": "acc_final"}), on=["arch", "sigma"], how="left")


def safe_table(s):
    """Menor sigma a partir do qual o ataque fica seguro em todos os ruídos maiores da grade."""
    linhas = []
    for (exp, atk, rodada), g in s.groupby(["experiment", "attack", "round"]):
        g = g.sort_values("sigma")
        if len(g) < 2:  # só o caso sem DP: não há curva de ruído
            continue
        # seguro neste sigma e em todos os maiores
        seguro_daqui = g["seguro"].astype(int)[::-1].cummin()[::-1].astype(bool)
        ok = g[seguro_daqui]
        sem_dp = g[g["sigma"] == 0]
        linha = dict(experiment=exp, attack=atk, round=rodada,
                     ssim_sem_dp=sem_dp["ssim"].iloc[0] if len(sem_dp) else np.nan,
                     seguro_sem_dp=bool(sem_dp["seguro"].iloc[0]) if len(sem_dp) else None)
        if len(ok):
            r = ok.iloc[0]
            linha.update(sigma_seguro=r["sigma"], epsilon_seguro=r["epsilon"],
                         epsilon_round_seguro=r["epsilon_round"], ssim_no_limiar=r["ssim"])
        linhas.append(linha)
    return pd.DataFrame(linhas)


def missing(s):
    """Unidades dos YAMLs do E3 sem nenhum resultado."""
    feitos = {(e, a, float(sg), int(r)) for e, a, sg, r in s[CHAVES].to_numpy()}
    faltam = []
    for exp, (_, _, path) in PERFIS.items():
        cfg = yaml.safe_load(open(path))
        for grade in cfg["grids"]:
            for valores in itertools.product(*grade.values()):
                c = {**cfg["base"], **dict(zip(grade, valores))}
                for atk in ([c.pop("attack")] if "attack" in c else cfg["attacks"]):
                    chave = (exp, atk, float(c["dp_sigma"] or 0), int(c["round"]))
                    if chave not in feitos:
                        faltam.append(chave)
    return sorted(set(faltam))


def eps_curto(e):
    """Epsilon compacto para o eixo: 8.2 | 87 | 1421 | 4e4 | 6e8."""
    if pd.isna(e):
        return "∞"
    if e < 100:
        return f"{e:.2g}"
    return f"{e:.0f}" if e < 1e4 else f"{e:.0e}".replace("e+0", "e").replace("e+", "e")


def referencias(ax, acaso, xmax):
    ax.axhline(SEGURO, color="#c0392b", linestyle="--", linewidth=1, zorder=1)
    ax.text(xmax, SEGURO + 0.012, f"limiar de segurança ({SEGURO})", ha="right", va="bottom",
            fontsize=8, color="#c0392b")
    ref = acaso.get("chance_class")
    if ref is not None:
        ax.axhline(ref, color=MUTED, linestyle=":", linewidth=1, zorder=1)
        ax.text(xmax, ref - 0.012, f"acaso: imagem da mesma classe ({ref:.2f})", ha="right",
                va="top", fontsize=8, color=MUTED)


def ig(s, exp):
    return s[(s["experiment"] == exp) & (s["attack"] == "ig")]


def plot_ruido(s, acaso):
    """IG na rodada 0: SSIM x sigma (varredura densa), com o epsilon de 50 rodadas sob cada sigma.
    Um painel por perfil (o epsilon de cada sigma muda com o perfil)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, layout="constrained")
    xs = np.arange(len(SIGMAS))
    for ax, exp in zip(axes, PERFIS):
        estilo(ax)
        cor = COR_PERFIL[exp]
        f = ig(s, exp)
        f = f[f["round"] == 0].set_index("sigma").reindex(SIGMAS)
        ax.vlines(xs, f["ssim_lo"], f["ssim_hi"], color=cor, linewidth=1, zorder=2)
        ax.plot(xs, f["ssim"], "-o", color=cor, linewidth=2, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        for i in (0, len(xs) - 1):  # valor só nas pontas
            ax.annotate(f"{f['ssim'].iloc[i]:.2f}", (xs[i], f["ssim_hi"].iloc[i]), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
        rotulos = ["sem DP\nε = ∞"] + [f"σ = {sg:g}\nε = {eps_curto(e)}"
                                       for sg, e in zip(SIGMAS[1:], f["epsilon"].iloc[1:])]
        ax.set_xticks(xs, rotulos, fontsize=8)
        ax.set_xlim(-0.5, len(xs) - 0.5)
        ax.set_ylim(0, YMAX)
        ax.set_xlabel("menos ruído  ←   σ do DP-SGD (ε de 50 rodadas, δ = 1e-5)   →  mais ruído",
                      color=MUTED, fontsize=9)
        ax.set_title(f"{CURTO[exp]} · IG, rodada 0")
        referencias(ax, acaso, len(xs) - 0.55)
    axes[0].set_ylabel("SSIM médio")
    return fig


def plot_rodadas(s):
    """IG: mapa de calor sigma x rodada, um por perfil. A escala de cor vai até o limiar de 0,4."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, exp in zip(axes, PERFIS):
        f = ig(s, exp)
        rodadas = RODADAS[exp]
        m = f.pivot_table(index="sigma", columns="round", values="ssim") \
            .reindex(index=SIGMAS_FL, columns=rodadas).to_numpy(dtype=float)
        ax.imshow(m, cmap=AZUIS, vmin=0, vmax=SEGURO, aspect="auto")
        for (i, j), v in np.ndenumerate(m):
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", fontsize=9, color=MUTED)
            else:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color=SURFACE if v > 0.2 else INK, fontweight="bold")
        ax.set_xticks(range(len(rodadas)), [str(r) for r in rodadas])
        ax.set_yticks(range(len(SIGMAS_FL)), ["sem DP"] + [f"σ = {x:g}" for x in SIGMAS_FL[1:]])
        ax.tick_params(length=0, labelcolor=INK)
        for lado in ax.spines.values():
            lado.set_visible(False)
        ax.set_xlabel("rodada do FL")
        ax.set_title(f"{CURTO[exp]} · IG")
    sm = plt.cm.ScalarMappable(cmap=AZUIS, norm=plt.Normalize(0, SEGURO))
    fig.colorbar(sm, ax=axes, shrink=0.85, label=f"SSIM médio (escala até o limiar de {SEGURO})")
    fig.text(0.0, -0.02, "—: não rodado. O silo treina 50 rodadas e o device 500 (com 50, a CNN "
             "não saía da classe majoritária).", fontsize=8, color=MUTED, ha="left", va="top")
    return fig


def plot_priv_util(s, acaso):
    """Por nível de ruído (só os que têm treino FL): o pior caso do IG entre as rodadas (em cima)
    e a acurácia de teste do FL na rodada final (embaixo). Duas medidas, dois gráficos."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, layout="constrained")
    xs = np.arange(len(SIGMAS_FL))
    for exp in PERFIS:
        cor = COR_PERFIL[exp]
        f = ig(s, exp)
        f = f[f["sigma"].isin(SIGMAS_FL)]
        pior = f.groupby("sigma")["ssim"].max().reindex(SIGMAS_FL)
        acc = f.groupby("sigma")["acc_final"].first().reindex(SIGMAS_FL)
        for ax, y in [(a1, pior), (a2, acc)]:
            ax.plot(xs, y, "-o", color=cor, linewidth=2, markersize=8, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, zorder=3, label=CURTO[exp])
            ax.annotate(CURTO[exp], (xs[-1], y.iloc[-1]), xytext=(10, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
    for ax in (a1, a2):
        estilo(ax)
        ax.set_xlim(-0.4, len(xs) + 0.6)  # espaço para os rótulos diretos
    a1.set_ylim(0, YMAX)
    referencias(a1, acaso, len(xs) + 0.5)
    a1.set_ylabel("SSIM do IG na pior rodada\n(vazamento)")
    a1.legend(loc="upper left", bbox_to_anchor=(0, 1.18), ncol=2, frameon=False)
    a2.set_ylim(0, 0.7)
    a2.axhline(1 / 62, color=MUTED, linestyle=":", linewidth=1)
    a2.text(len(xs) + 0.5, 1 / 62 + 0.01, "acaso (1/62)", ha="right", va="bottom", fontsize=8,
            color=MUTED)
    a2.set_ylabel("acurácia de teste do FL\nna rodada final (utilidade)")
    a2.set_xticks(xs, ["sem DP"] + [f"σ = {x:g}" for x in SIGMAS_FL[1:]])
    a2.set_xlabel("menos ruído  ←   σ do DP-SGD   →  mais ruído", color=MUTED, fontsize=9)
    return fig


def main():
    d, thr, acaso = load()
    acc = load_accuracy()
    s = summarize(d, acc)
    faltam = missing(s)
    print(f"Limiar de sucesso do E1 (LFW): {thr:.4f} | limiar de segurança: SSIM médio <= {SEGURO}")
    print(f"Unidades sem resultado: {len(faltam)}")
    for f in faltam:
        print("  ", dict(zip(CHAVES, f)))
    s.to_csv(f"{RES}/e3_summary.csv", index=False)
    seg = safe_table(s)
    seg.to_csv(f"{RES}/e3_safe.csv", index=False)

    cols = CHAVES + ["n", "ssim", "ssim_lo", "ssim_hi", "success", "success_lo", "success_hi",
                     "label_acc", "epsilon", "epsilon_round", "acc_final", "seguro"]
    pd.set_option("display.width", 200)
    print("\n" + s.sort_values(CHAVES)[cols].round(4).to_string(index=False))
    print("\nMenor ruído seguro por perfil, ataque e rodada (seguro nele e em todo ruído maior):")
    print(seg.round(4).to_string(index=False))
    print("\nAcurácia final do FL por nível de ruído:")
    final = acc[acc["round"] == acc.groupby("arch")["round"].transform("max")]
    print(final.pivot_table(index="sigma", columns="arch", values="test_acc").round(4).to_string())

    os.makedirs(FIGS, exist_ok=True)
    for nome, fig in [("e3_ruido", plot_ruido(s, acaso)), ("e3_rodadas", plot_rodadas(s)),
                      ("e3_priv_util", plot_priv_util(s, acaso))]:
        for ext in ["pdf", "png"]:
            fig.savefig(f"{FIGS}/{nome}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"\nFiguras em {FIGS}/")


if __name__ == "__main__":
    main()
