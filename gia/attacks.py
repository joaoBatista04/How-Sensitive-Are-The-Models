"""Ataques de inversão de gradiente. Único arquivo que importa o breaching.

run_attack(nome, model, update, meta, attack_cfg) -> (x_rec, y_rec)

meta: dict com n, B, epochs, lr, labels (verdadeiros, usados só pelo IG e pela
chance_class), shape (C, H, W), num_classes e, para as baselines de acaso,
X_pool / y_pool (o dataset inteiro, uint8), X_mean (imagem média), x_true
(imagens-alvo) e seed.
"""
import math

import breaching
import torch
from omegaconf import DictConfig, OmegaConf

from gia.data import to_float

# Nome do ataque -> (config base do breaching, sobrescritas, recebe os rótulos?)
BREACHING_ATTACKS = {
    # DLG: otimiza imagem e rótulo juntos (L-BFGS, distância euclidiana).
    "dlg": ("deepleakage", {}, False),
    # iDLG: mesmo DLG, mas o rótulo é extraído do gradiente da última camada.
    "idlg": ("deepleakage", {"attack_type": "optimization", "label_strategy": "iDLG"}, False),
    # Inverting Gradients: cosseno + variação total, Adam, rótulos conhecidos.
    "ig": ("invertinggradients", {}, True),
}


def _breaching_attack(nome, model, update, meta, attack_cfg):
    base, overrides, usa_rotulos = BREACHING_ATTACKS[nome]
    tau = meta["epochs"] * math.ceil(meta["n"] / meta["B"])
    if tau != 1:
        raise NotImplementedError("atualização com vários passos (tau > 1) entra no E2")

    cfg = breaching.get_attack_config(base)
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, overrides)
    if "iterations" in attack_cfg:
        cfg.optim.max_iterations = attack_cfg["iterations"]
    cfg.optim.callback = 10**9  # silencia o log por iteração

    device = next(model.parameters()).device
    setup = dict(device=device, dtype=torch.float)
    attacker = breaching.attacks.prepare_attack(model, torch.nn.CrossEntropyLoss(), cfg, setup)

    # Dados em [0, 1] sem normalização: média 0 e desvio 1.
    data_cfg = DictConfig(dict(
        modality="vision", task="classification", size=meta["n"], classes=meta["num_classes"],
        shape=list(meta["shape"]), normalize=False, mean=[0.0] * 3, std=[1.0] * 3,
    ))
    names = [k for k, _ in model.named_parameters()]
    # Com um único passo de SGD, Δw = -lr * g, então o gradiente é -Δw / lr.
    grads = [-update[k] / meta["lr"] for k in names]
    server_payload = [dict(parameters=list(model.parameters()),
                           buffers=list(model.buffers()), metadata=data_cfg)]
    shared_data = [dict(gradients=grads, buffers=None, metadata=dict(
        num_data_points=meta["n"],
        labels=meta["labels"].to(device) if usa_rotulos else None,
        local_hyperparams=None,
    ))]
    rec, _ = attacker.reconstruct(server_payload, shared_data, {}, dryrun=False)
    return rec["data"].detach().clamp(0, 1), rec["labels"].detach().long().view(-1)


def _chance_attack(nome, meta):
    """Baselines de acaso: passam pelo mesmo pipeline de métricas que os ataques reais."""
    X, y, n = meta["X_pool"], meta["y_pool"], meta["n"]
    g = torch.Generator().manual_seed(meta.get("seed", 0))
    if nome == "chance_noise":
        x_rec = torch.rand(n, *meta["shape"], generator=g)
        y_rec = torch.randint(0, meta["num_classes"], (n,), generator=g)
    elif nome == "chance_mean":
        x_rec = meta["X_mean"].unsqueeze(0).repeat(n, 1, 1, 1)
        y_rec = torch.randint(0, meta["num_classes"], (n,), generator=g)
    elif nome == "chance_class":
        y_rec = meta["labels"].cpu()
        idx = []
        for c, alvo in zip(y_rec.tolist(), meta["x_true"].cpu()):
            # outra imagem da mesma classe (nunca a própria imagem-alvo)
            mesma_classe = torch.where(y == c)[0]
            mesma_classe = mesma_classe[(to_float(X[mesma_classe]) != alvo).flatten(1).any(1)]
            idx.append(mesma_classe[torch.randint(len(mesma_classe), (1,), generator=g)].item())
        x_rec = to_float(X[idx])
    else:
        raise ValueError(f"ataque desconhecido: {nome}")
    return x_rec, y_rec


def run_attack(nome, model, update, meta, attack_cfg):
    if nome in BREACHING_ATTACKS:
        return _breaching_attack(nome, model, update, meta, attack_cfg or {})
    return _chance_attack(nome, meta)
