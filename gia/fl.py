"""Treino local do cliente, versão diferenciável dele e o loop de FedAvg."""
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from gia.data import client_partition, load_dataset, to_float, train_test_split
from gia.models import build_model
from gia.utils import set_seed

CKPT_ROOT = "checkpoints"


def local_train(model, x, y, B, epochs, lr, dp=None):
    """SGD local sem embaralhar; devolve Δw = w_depois - w_antes (dict nome -> tensor).

    Faz tau = epochs * ceil(n / B) passos, percorrendo os minibatches sempre na mesma ordem.
    """
    if dp is not None:
        raise NotImplementedError("DP (Opacus) entra junto com o E3")
    antes = {k: v.detach().clone() for k, v in model.named_parameters()}
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for i in range(0, len(x), B):
            opt.zero_grad()
            F.cross_entropy(model(x[i:i + B]), y[i:i + B]).backward()
            opt.step()
    return {k: v.detach() - antes[k] for k, v in model.named_parameters()}


def functional_local_update(model, x, y, B, epochs, lr):
    """O mesmo Δw de local_train, mas diferenciável em relação a x (torch.func)."""
    p0 = {k: v.detach() for k, v in model.named_parameters()}
    p = p0
    for _ in range(epochs):
        for i in range(0, len(x), B):              # mesma ordem que local_train
            xb, yb = x[i:i + B], y[i:i + B]
            loss = lambda q: F.cross_entropy(functional_call(model, q, (xb,)), yb)  # noqa: E731
            g = torch.func.grad(loss)(p)
            p = {k: p[k] - lr * g[k] for k in p}
    return {k: p[k] - p0[k] for k in p}


def ckpt_dir(dataset, arch, dp_epsilon=None):
    nome = f"{dataset}_{arch}" + (f"_dp{dp_epsilon}" if dp_epsilon is not None else "")
    return os.path.join(CKPT_ROOT, nome)


@torch.no_grad()
def accuracy(model, X, y, device, chunk=2000):
    model.eval()
    acertos = 0
    for i in range(0, len(X), chunk):
        pred = model(to_float(X[i:i + chunk]).to(device)).argmax(1)
        acertos += (pred.cpu() == y[i:i + chunk]).sum().item()
    return acertos / len(X)


def fedavg(cfg, device):
    """Treina o FL e salva round_XXX.pt nas rodadas pedidas. Devolve a acurácia por rodada."""
    set_seed(cfg.get("seed", 0))
    X, y = load_dataset(cfg["dataset"])
    teste = torch.from_numpy(train_test_split(y.numpy(), cfg["test_frac"])[1])
    clientes = client_partition(y, cfg)
    model = build_model(cfg["arch"], num_classes=int(y.max()) + 1).to(device)
    out = ckpt_dir(cfg["dataset"], cfg["arch"], cfg.get("dp_epsilon"))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "fl_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)  # o run_trial confere a partição com isto
    # Determinismo: sem isto, o retreino (para salvar rodadas novas) pode divergir do original.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    rng = np.random.default_rng(cfg.get("seed", 0))
    historico = []
    for r in range(1, cfg["rounds"] + 1):
        escolhidos = rng.choice(cfg["n_clients"], cfg["clients_per_round"], replace=False)
        soma, total = None, 0
        for k in escolhidos:
            idx = clientes[k]
            n = cfg.get("n_local") or len(idx)
            idx = torch.from_numpy(rng.choice(idx, size=min(n, len(idx)), replace=False))  # embaralha
            xb, yb = to_float(X[idx]).to(device), y[idx].to(device)
            dw = local_train(copy.deepcopy(model), xb, yb, cfg["B"], cfg["epochs"], cfg["lr"],
                             cfg.get("dp"))
            soma = {n_: len(idx) * v for n_, v in dw.items()} if soma is None else \
                {n_: soma[n_] + len(idx) * v for n_, v in dw.items()}
            total += len(idx)
        with torch.no_grad():
            for nome, p in model.named_parameters():
                p.add_(soma[nome] / total)
        acc = accuracy(model, X[teste], y[teste], device)
        historico.append(dict(dataset=cfg["dataset"], arch=cfg["arch"],
                              dp_epsilon=cfg.get("dp_epsilon"), round=r, test_acc=acc))
        print(f"rodada {r:3d}  acurácia de teste {acc:.4f}", flush=True)
        if r in cfg["save_rounds"]:
            path = os.path.join(out, f"round_{r:03d}.pt")
            if os.path.exists(path):
                # Não sobrescreve: resultados já gravados usaram este checkpoint. Só confere se o
                # treino de agora chegou no mesmo lugar (o não determinismo da GPU pode afastar).
                antigo = torch.load(path, map_location=device)
                dif = max((antigo[k] - v).abs().max().item() for k, v in model.state_dict().items())
                print(f"  {path} já existe; mantido. Diferença máxima para o treino atual: {dif:.2e}")
            else:
                torch.save(model.state_dict(), path)
    return historico
