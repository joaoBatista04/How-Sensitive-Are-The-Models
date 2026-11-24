"""Métricas de qualidade da reconstrução e limiar de sucesso."""
import functools

import lpips
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure


@functools.lru_cache(maxsize=None)
def _lpips_net(device):
    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


@torch.no_grad()
def _lpips_matrix(a, b):
    """Matriz (len(a), len(b)) de LPIPS. Imagens em [0, 1]."""
    net = _lpips_net(str(a.device))
    n, m = len(a), len(b)
    aa = a.repeat_interleave(m, 0) * 2 - 1
    bb = b.repeat(n, 1, 1, 1) * 2 - 1
    return net(aa, bb).view(n, m)


@torch.no_grad()
def image_metrics(x_rec, x_true, y_rec, y_true):
    """Uma entrada por imagem-alvo com SSIM, PSNR, LPIPS e acerto do rótulo.

    Com B > 1, pareia reconstruções e originais pelo algoritmo húngaro sobre o LPIPS.
    """
    device = x_true.device
    x_rec, y_rec, y_true = x_rec.to(device).clamp(0, 1), y_rec.to(device), y_true.to(device)
    custo = _lpips_matrix(x_rec, x_true)
    lin, col = linear_sum_assignment(custo.cpu().numpy())  # lin: reconstrução, col: original
    rows = []
    for i, j in zip(lin, col):
        a, b = x_rec[i:i + 1], x_true[j:j + 1]
        rows.append(dict(
            image_idx=int(j),
            ssim=structural_similarity_index_measure(a, b, data_range=1.0).item(),
            psnr=peak_signal_noise_ratio(a, b, data_range=1.0).item(),
            lpips=custo[i, j].item(),
            label_correct=bool(y_rec[i] == y_true[j]) if i < len(y_rec) else False,
        ))
    return sorted(rows, key=lambda r: r["image_idx"])


def success_threshold(csv_e1, q=0.95):
    """Limiar de sucesso por dataset: percentil 95 do SSIM das baselines de acaso no E1."""
    df = pd.read_csv(csv_e1, usecols=["attack", "dataset", "ssim"])
    acaso = df[df["attack"].str.startswith("chance_")]
    return acaso.groupby("dataset")["ssim"].quantile(q).to_dict()
