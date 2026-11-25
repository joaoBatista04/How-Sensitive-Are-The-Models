"""Sensibilidade por camada: norma de Frobenius de d(saída)/dx, estimada por Hutchinson.

||J||_F^2 = E_v[ ||J v||^2 ],  v ~ N(0, I).  Só usa produtos jacobiano-vetor (torch.func.jvp),
então não monta o jacobiano (parâmetros x pixels), que não caberia na memória da ResNet-18.
"""
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, jvp

from gia.fl import functional_local_update

N_PROBES = 16


def frobenius(f, x, n_probes=N_PROBES, seed=0):
    """f: x -> dict de tensores por camada. Devolve a norma estimada por camada e a total."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    acc = None
    for _ in range(n_probes):
        v = torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)
        _, jv = jvp(f, (x,), (v,))
        sq = {k: t.detach().pow(2).sum() for k, t in jv.items()}
        acc = sq if acc is None else {k: acc[k] + sq[k] for k in acc}
    out = {k: (s / n_probes).sqrt().item() for k, s in acc.items()}
    out["total"] = (sum(acc.values()) / n_probes).sqrt().item()
    return out


def _params(model):
    return {k: v.detach() for k, v in model.named_parameters()}


def layer_sensitivity(model, x, y, n_probes=N_PROBES, seed=0):
    """Sensibilidade do gradiente da perda em relação à entrada (a métrica do SBSeg)."""
    p = _params(model)

    def f(xx):
        return grad(lambda q: F.cross_entropy(functional_call(model, q, (xx,)), y))(p)
    return frobenius(f, x, n_probes, seed)


def update_sensitivity(model, x, y, B, epochs, lr, n_probes=N_PROBES, seed=0, clip=None):
    """Sensibilidade da atualização Δw inteira (tau passos locais) em relação à entrada.

    Com clip (DP), mede o DP-SGD sem o ruído: o ruído não depende de x."""
    return frobenius(lambda xx: functional_local_update(model, xx, y, B, epochs, lr, clip),
                     x, n_probes, seed)
