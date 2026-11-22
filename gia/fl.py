"""Treino local do cliente. (fedavg e functional_local_update entram na semana 3.)"""
import torch
import torch.nn.functional as F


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
