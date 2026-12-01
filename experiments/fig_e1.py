"""Figura do E1: uma imagem-alvo por dataset, com a reconstrução de cada ataque e os três chutes.

Uso:  .venv/bin/python experiments/fig_e1.py [--seed-lfw S] [--seed-cifar S]

Lê results/e1.csv e as imagens de results/img_e1/<trial_id>_<ataque>.png (original em cima,
reconstrução embaixo, gravadas pelo run.py com --images). Mesma seed = mesma imagem-alvo para
todas as abordagens. Para cada dataset (LeNet-sigmoide), usa a seed pedida ou a primeira que
tem imagem das seis abordagens.
Linhas: LFW e CIFAR-100. Colunas: original, DLG, iDLG, IG, ruído, imagem média e mesma classe.
Grava results/figs/e1_chutes.{pdf,png}.
"""
import argparse
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES, FIGS, IMG = "results", "results/figs", "results/img_e1"
ABORDAGENS = [("dlg", "DLG"), ("idlg", "iDLG"), ("ig", "IG"), ("chance_noise", "Ruído"),
              ("chance_mean", "Imagem\nmédia"), ("chance_class", "Mesma\nclasse")]
DATASETS = [("lfw", "LFW"), ("cifar100", "CIFAR-100")]


def recorta(path):
    """Grade do torchvision com nrow=1 e padding 2: original em [2:34], reconstrução em [36:68]."""
    img = plt.imread(path)[..., :3]
    return img[2:34, 2:34], img[36:68, 2:34]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-lfw", type=int, default=None)
    ap.add_argument("--seed-cifar", type=int, default=None)
    args = ap.parse_args()
    pedida = {"lfw": args.seed_lfw, "cifar100": args.seed_cifar}

    d = pd.read_csv(f"{RES}/e1.csv", usecols=["trial_id", "attack", "dataset", "arch", "seed",
                                               "ssim"])
    d = d[(d["arch"] == "lenet_sigmoid") & d["attack"].isin([a for a, _ in ABORDAGENS])]
    d["path"] = IMG + "/" + d["trial_id"] + "_" + d["attack"] + ".png"
    d = d[d["path"].map(os.path.exists)]

    n_col = len(ABORDAGENS) + 1
    fig, axs = plt.subplots(len(DATASETS), n_col, figsize=(1.3 * n_col, 1.75 * len(DATASETS)))
    for i, (ds, nome_ds) in enumerate(DATASETS):
        g = d[d["dataset"] == ds]
        completas = g.groupby("seed")["attack"].nunique()
        completas = sorted(completas[completas == len(ABORDAGENS)].index)
        if not completas:
            raise SystemExit(f"{ds}: nenhuma seed com as imagens das seis abordagens")
        s = pedida[ds] if pedida[ds] is not None else completas[0]
        for j, (atk, nome) in enumerate(ABORDAGENS):
            linha = g[(g["seed"] == s) & (g["attack"] == atk)].iloc[0]
            original, rec = recorta(linha["path"])
            if j == 0:
                axs[i, 0].imshow(original)
                axs[i, 0].set_ylabel(nome_ds, fontsize=9, fontweight="bold")
            axs[i, j + 1].imshow(rec)
        print(f"{nome_ds}: seed {s} (seeds possíveis: {completas[:10]}...)")
    for j, nome in enumerate(["Original"] + [n for _, n in ABORDAGENS]):
        axs[0, j].set_title(nome, fontsize=8)
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(pad=0.3)
    # separa os ataques dos chutes (depois do tight_layout, que move os eixos)
    x = (axs[0, 3].get_position().x1 + axs[0, 4].get_position().x0) / 2
    fig.add_artist(plt.Line2D([x, x], [0.02, 0.98], color="0.6", linewidth=1,
                              linestyle="--", transform=fig.transFigure))
    os.makedirs(FIGS, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(f"{FIGS}/e1_chutes.{ext}", dpi=300, bbox_inches="tight")
    print(f"{FIGS}/e1_chutes.png")


if __name__ == "__main__":
    main()
