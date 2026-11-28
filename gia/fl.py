"""Treino local do cliente, versão diferenciável dele e o loop de FedAvg."""
import copy
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from gia.data import client_partition, load_dataset, to_float, train_test_split, victim_client
from gia.models import build_model
from gia.utils import set_seed

CKPT_ROOT = "checkpoints"


def _clipped_grad(model, p, xb, yb, clip, normas_out=None):
    """DP-SGD sem o ruído: média dos gradientes por amostra, cada um cortado em norma `clip`.

    Mesma regra do DPOptimizer do Opacus (fator min(1, C / (||g_i|| + 1e-6))). Diferenciável em
    relação a xb, então serve tanto ao treino quanto à sensibilidade de Δw. Com normas_out (lista),
    guarda nela as normas dos gradientes por amostra antes do corte (para escolher C).
    """
    def perda_1(q, x1, y1):
        return F.cross_entropy(functional_call(model, q, (x1[None],)), y1[None])
    g = vmap(grad(perda_1), in_dims=(None, 0, 0))(p, xb, yb)  # cada tensor: (b, *forma)
    normas = torch.sqrt(sum(t.flatten(1).pow(2).sum(1) for t in g.values()))
    if normas_out is not None:
        normas_out.append(normas.detach().cpu())
    fator = (clip / (normas + 1e-6)).clamp(max=1.0)
    return {k: torch.einsum("i,i...->...", fator, t) / len(xb) for k, t in g.items()}


def _dp_local_train(model, x, y, B, epochs, lr, dp, normas_out=None):
    """DP-SGD com lotes fixos (sem amostragem de Poisson, decisão do E3)."""
    p0 = {k: v.detach() for k, v in model.named_parameters()}
    p = p0
    desvio = dp["noise_multiplier"] * dp["max_grad_norm"]
    for _ in range(epochs):
        for i in range(0, len(x), B):
            xb, yb = x[i:i + B], y[i:i + B]
            g = _clipped_grad(model, p, xb, yb, dp["max_grad_norm"], normas_out)
            # Ruído N(0, (sigma*C)^2) na soma dos gradientes cortados, dividida pelo tamanho do lote.
            p = {k: (p[k] - lr * (g[k] + desvio * torch.randn_like(g[k]) / len(xb))).detach()
                 for k in p}
    return {k: p[k] - p0[k] for k in p}


def _epsilon(sigma, q, passos, delta):
    """Epsilon do contador RDP do Opacus (ordens padrão: é um limite superior válido)."""
    from opacus.accountants import RDPAccountant
    acc = RDPAccountant()
    acc.history = [(sigma, q, passos)]
    return acc.get_epsilon(delta)


def dp_params(cfg):
    """Parâmetros de DP de um treino FL: None sem DP; senão clipping, ruído, delta e epsilons.

    O ruído vem de `dp_sigma` (direto) ou de `dp_epsilon` (meta, convertida pelo contador RDP).
    A varredura do E3 usa dp_sigma: a transição do ataque fica em sigma ~0,001-0,1, onde o
    epsilon passa de 1e5 e não serve para definir a grade. A contabilidade supõe
    (conservador) que o cliente participa de todas as rodadas: passos = rodadas * tau e taxa de
    amostragem = B / n_local. Com lotes fixos, é uma aproximação (o Opacus supõe Poisson).
    """
    if cfg.get("dp_epsilon") is None and cfg.get("dp_sigma") is None:
        return None
    if "max_grad_norm" in cfg and cfg["max_grad_norm"] is None:
        raise ValueError("DP sem C: passe --set max_grad_norm=<C>")
    n, B = cfg["n_local"], cfg["B"]
    delta = cfg.get("dp_delta", 1e-5)
    tau = cfg["epochs"] * math.ceil(n / B)
    passos = cfg["rounds"] * tau
    if cfg.get("dp_sigma") is not None:
        sigma = float(cfg["dp_sigma"])
    else:
        from opacus.accountants.utils import get_noise_multiplier
        sigma = get_noise_multiplier(target_epsilon=cfg["dp_epsilon"], target_delta=delta,
                                     sample_rate=B / n, steps=passos, accountant="rdp")
    def eps(k):  # sigma = 0 (só clipping, ablação): sem garantia formal
        return _epsilon(sigma, B / n, k, delta) if sigma > 0 else math.inf
    return dict(max_grad_norm=cfg.get("max_grad_norm", 1.0), noise_multiplier=sigma,
                delta=delta, steps=passos, epsilon=eps(passos),
                # uma única atualização (tau passos): o que protege contra quem ataca um Δw
                epsilon_round=eps(tau))


def local_train(model, x, y, B, epochs, lr, dp=None, normas_out=None):
    """SGD local sem embaralhar; devolve Δw = w_depois - w_antes (dict nome -> tensor).

    Faz tau = epochs * ceil(n / B) passos, percorrendo os minibatches sempre na mesma ordem.
    Com dp (saída de dp_params), faz DP-SGD: clipping por amostra e ruído gaussiano.
    """
    if dp is not None:
        return _dp_local_train(model, x, y, B, epochs, lr, dp, normas_out)
    antes = {k: v.detach().clone() for k, v in model.named_parameters()}
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for i in range(0, len(x), B):
            opt.zero_grad()
            F.cross_entropy(model(x[i:i + B]), y[i:i + B]).backward()
            opt.step()
    return {k: v.detach() - antes[k] for k, v in model.named_parameters()}


def functional_local_update(model, x, y, B, epochs, lr, clip=None):
    """O mesmo Δw de local_train, mas diferenciável em relação a x (torch.func).

    Com clip, é o DP-SGD sem o ruído (o ruído não depende de x).
    """
    p0 = {k: v.detach() for k, v in model.named_parameters()}
    p = p0
    for _ in range(epochs):
        for i in range(0, len(x), B):              # mesma ordem que local_train
            xb, yb = x[i:i + B], y[i:i + B]
            if clip is None:
                loss = lambda q: F.cross_entropy(functional_call(model, q, (xb,)), yb)  # noqa: E731
                g = grad(loss)(p)
            else:
                g = _clipped_grad(model, p, xb, yb, clip)
            p = {k: p[k] - lr * g[k] for k in p}
    return {k: p[k] - p0[k] for k in p}


def ckpt_dir(cfg):
    """checkpoints/<dataset>_<arch>[_<ckpt_tag>][_dp<eps>][_sigma<sigma>]/

    ckpt_tag separa treinos com a mesma arquitetura e outro desenho (ex.: device com 500 rodadas).
    Com dp_scope: victim (só a vítima usa DP): ..._vitima_C<C>_sigma<sigma>/ ou ..._vitima_semdp/."""
    nome = f"{cfg['dataset']}_{cfg['arch']}"
    if cfg.get("ckpt_tag"):
        nome += f"_{cfg['ckpt_tag']}"
    if cfg.get("dp_scope") == "victim":
        if cfg.get("dp_sigma") is None:
            return os.path.join(CKPT_ROOT, nome + "_vitima_semdp")
        return os.path.join(CKPT_ROOT, f"{nome}_vitima_C{float(cfg['max_grad_norm']):g}"
                                       f"_sigma{float(cfg['dp_sigma']):g}")
    if cfg.get("dp_epsilon") is not None:
        nome += f"_dp{cfg['dp_epsilon']}"
    if cfg.get("dp_sigma") is not None:
        nome += f"_sigma{cfg['dp_sigma']}"
    return os.path.join(CKPT_ROOT, nome)


@torch.no_grad()
def predict(model, X, device, chunk=2000):
    model.eval()
    return torch.cat([model(to_float(X[i:i + chunk]).to(device)).argmax(1).cpu()
                      for i in range(0, len(X), chunk)])


def accuracy(model, X, y, device, chunk=2000):
    return (predict(model, X, device, chunk) == y).float().mean().item()


def weighted_accuracy(acerto, y, peso):
    """Acurácia na distribuição de classes de um cliente: soma_c peso_c * acurácia da classe c."""
    total = torch.bincount(y, minlength=len(peso)).clamp(min=1)
    por_classe = torch.zeros(len(peso)).index_add_(0, y, acerto.float()) / total
    return float((peso * por_classe).sum())


def fedavg(cfg, device):
    """Treina o FL e salva round_XXX.pt nas rodadas pedidas. Devolve a acurácia por rodada."""
    set_seed(cfg.get("seed", 0))
    X, y = load_dataset(cfg["dataset"])
    teste = torch.from_numpy(train_test_split(y.numpy(), cfg["test_frac"])[1])
    clientes = client_partition(y, cfg)
    model = build_model(cfg["arch"], num_classes=int(y.max()) + 1).to(device)
    out = ckpt_dir(cfg)
    os.makedirs(out, exist_ok=True)
    dp = dp_params(cfg)
    if dp is not None:
        print(f"DP: sigma={dp['noise_multiplier']:.4f} epsilon={dp['epsilon']:.4g} "
              f"(1 rodada: {dp['epsilon_round']:.4g}) delta={dp['delta']} "
              f"C={dp['max_grad_norm']} ({dp['steps']} passos)", flush=True)
    with open(os.path.join(out, "fl_config.json"), "w") as f:
        # o run_trial confere a partição com isto e lê daqui o ruído da DP
        json.dump({**cfg, "dp": dp}, f, indent=2)
    # Determinismo: sem isto, o retreino (para salvar rodadas novas) pode divergir do original.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Vítima: o cliente que o ataque escolhe (mesma seed do ataque). A acurácia na distribuição de
    # classes dela é gravada em todo treino; com dp_scope: victim, só ela aplica o DP-SGD.
    vitima = int(victim_client(y, cfg, cfg.get("victim_seed", 0)))
    so_vitima = cfg.get("dp_scope") == "victim"
    peso_v = torch.bincount(y[torch.from_numpy(clientes[vitima])], minlength=int(y.max()) + 1).float()
    peso_v /= peso_v.sum()
    y_teste = y[teste]

    rng = np.random.default_rng(cfg.get("seed", 0))
    historico = []
    for r in range(1, cfg["rounds"] + 1):
        escolhidos = rng.choice(cfg["n_clients"], cfg["clients_per_round"], replace=False)
        soma, total, normas = None, 0, []
        for k in escolhidos:
            idx = clientes[k]
            n = cfg.get("n_local") or len(idx)
            idx = torch.from_numpy(rng.choice(idx, size=min(n, len(idx)), replace=False))  # embaralha
            xb, yb = to_float(X[idx]).to(device), y[idx].to(device)
            dp_k = None if so_vitima and k != vitima else dp
            dw = local_train(copy.deepcopy(model), xb, yb, cfg["B"], cfg["epochs"], cfg["lr"], dp_k,
                             normas if (dp_k is not None and k == vitima) else None)
            soma = {n_: len(idx) * v for n_, v in dw.items()} if soma is None else \
                {n_: soma[n_] + len(idx) * v for n_, v in dw.items()}
            total += len(idx)
        with torch.no_grad():
            for nome, p in model.named_parameters():
                p.add_(soma[nome] / total)
        acerto = predict(model, X[teste], device) == y_teste
        acc, acc_v = acerto.float().mean().item(), weighted_accuracy(acerto, y_teste, peso_v)
        linha = dict(dataset=cfg["dataset"], arch=cfg["arch"],
                     dp_epsilon=cfg.get("dp_epsilon"), dp_sigma=cfg.get("dp_sigma"),
                     round=r, test_acc=acc, test_acc_vitima=acc_v, vitima=vitima,
                     vitima_participou=bool(vitima in escolhidos))
        if so_vitima:  # só nos treinos da ablação, para não mudar a chave dos treinos antigos
            linha.update(dp_scope="victim", max_grad_norm=dp["max_grad_norm"] if dp else None)
        if normas:  # normas dos gradientes por amostra da vítima antes do corte
            t = torch.cat(normas)
            linha.update(norma_mediana=t.median().item(),
                         frac_cortada=(t > dp["max_grad_norm"]).float().mean().item())
        historico.append(linha)
        print(f"rodada {r:3d}  acurácia de teste {acc:.4f}  na distribuição da vítima {acc_v:.4f}"
              + (f"  norma mediana {linha['norma_mediana']:.3g} (cortadas: "
                 f"{100 * linha['frac_cortada']:.0f}%)" if normas else ""), flush=True)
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
