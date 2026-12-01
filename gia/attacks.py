import math

import breaching
import torch
from omegaconf import DictConfig, OmegaConf

from gia.data import to_float

BREACHING_ATTACKS = {
    "dlg": ("deepleakage", {}, False),
    "idlg": ("deepleakage", {"attack_type": "optimization", "label_strategy": "iDLG"}, False),
    "ig": ("invertinggradients", {}, True),
}


def idlg_labels(update, names, n):
    g_last = -update[names[-2]]
    return torch.argmin(g_last.sum(-1)).view(1).repeat(n)


def _breaching_attack(nome, model, update, meta, attack_cfg):
    base, overrides, usa_rotulos = BREACHING_ATTACKS[nome]
    n, B, lr = meta["n"], meta["B"], meta["lr"]
    tau = meta["epochs"] * math.ceil(n / B)
    names = [k for k, _ in model.named_parameters()]
    device = next(model.parameters()).device

    if usa_rotulos:
        labels = meta["labels"].to(device)
    elif nome == "idlg":
        labels = idlg_labels(update, names, n).to(device)
    else:
        if tau != 1:
            raise NotImplementedError("DLG com tau > 1 não está no desenho (saiu do E2)")
        labels = None

    cfg = breaching.get_attack_config(base)
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, overrides)
    if "iterations" in attack_cfg:
        cfg.optim.max_iterations = attack_cfg["iterations"]
    cfg.optim.callback = 10**9

    setup = dict(device=device, dtype=torch.float)
    attacker = breaching.attacks.prepare_attack(model, torch.nn.CrossEntropyLoss(), cfg, setup)

    data_cfg = DictConfig(dict(
        modality="vision", task="classification", size=n, classes=meta["num_classes"],
        shape=list(meta["shape"]), normalize=False, mean=[0.0] * 3, std=[1.0] * 3,
    ))
    if tau == 1:
        grads = [-update[k] / lr for k in names]
        hyper = None
    else:
        if n % B != 0:
            raise ValueError(f"multi-step exige n múltiplo de B (n={n}, B={B})")
        grads = [update[k] for k in names]
        por_passo = [labels[(t * B) % n:(t * B) % n + B] for t in range(tau)]
        hyper = dict(lr=lr, steps=tau, data_per_step=B, labels=por_passo)
    server_payload = [dict(parameters=list(model.parameters()),
                           buffers=list(model.buffers()), metadata=data_cfg)]
    shared_data = [dict(gradients=grads, buffers=None, metadata=dict(
        num_data_points=n, labels=labels, local_hyperparams=hyper,
    ))]
    rec, _ = attacker.reconstruct(server_payload, shared_data, {}, dryrun=False)
    return rec["data"].detach().clamp(0, 1), rec["labels"].detach().long().view(-1)


def _chance_attack(nome, meta):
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
