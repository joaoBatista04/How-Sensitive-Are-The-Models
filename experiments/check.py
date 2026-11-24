"""Validações antes do E2. Usa dados aleatórios (não carrega dataset) e modelos pequenos.

Uso:  .venv/bin/python experiments/check.py

1. local_train == functional_local_update (mesmo Δw, sem DP e sem embaralhar).
2. Multi-step do breaching: simulando os tau passos com os dados verdadeiros, ele reproduz Δw.
   Confere que a ordem dos minibatches e os rótulos por passo batem com local_train.
3. Hutchinson x norma de Frobenius exata (exata = soma de ||J e_i||^2 sobre a base de pixels).
4. Regra do iDLG em Δw com tau > 1 (B=1): fração de rótulos certos.
"""
import os
import sys

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gia.attacks import idlg_labels  # noqa: E402
from gia.fl import functional_local_update, local_train  # noqa: E402
from gia.models import build_model  # noqa: E402
from gia.sensitivity import layer_sensitivity  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
C = 62  # classes, como no LFW


def dados(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, 32, 32, generator=g).to(DEVICE), torch.randint(0, C, (n,), generator=g).to(DEVICE)


def modelo(arch, seed=0):
    torch.manual_seed(seed)
    return build_model(arch, C).to(DEVICE)


def diff_rel(a, b):
    num = sum((a[k] - b[k]).pow(2).sum() for k in a).sqrt()
    den = sum(a[k].pow(2).sum() for k in a).sqrt()
    return (num / den).item()


def check_functional():
    # Em float64 na CPU: testa a lógica sem o arredondamento do float32, que a profundidade
    # da ResNet-18 amplifica a cada passo (ver --resnet).
    print("\n[1] local_train x functional_local_update (n=8, B=4, epochs=3 -> tau=6, CPU fp64)")
    cpu = torch.device("cpu")
    x, y = dados(8)
    x, y = x.to(cpu, torch.float64), y.to(cpu)
    for arch in ["lenet_sigmoid", "cnn", "resnet18"]:
        m = modelo(arch).to(cpu, torch.float64)
        a = local_train(build_copy(m), x, y, 4, 3, 0.1)
        b = functional_local_update(m, x, y, 4, 3, 0.1)
        d = diff_rel(a, b)
        print(f"  {arch:14s} erro relativo = {d:.2e}  {'OK' if d < 1e-10 else 'FALHOU'}")


def build_copy(m):
    import copy
    return copy.deepcopy(m)


def check_breaching_multistep():
    print("\n[2] multi-step do breaching reproduz Δw (dados verdadeiros)")
    from breaching.attacks.auxiliaries.objectives import Euclidean
    impl = OmegaConf.create(dict(mixed_precision=False))
    for n, B, epochs in [(4, 4, 5), (16, 16, 2), (8, 4, 3)]:
        x, y = dados(n)
        m = modelo("lenet_sigmoid")
        upd = local_train(build_copy(m), x, y, B, epochs, 0.1)
        tau = epochs * (n // B)
        hyper = dict(lr=0.1, steps=tau, data_per_step=B,
                     labels=[y[(t * B) % n:(t * B) % n + B] for t in range(tau)])
        obj = Euclidean()
        obj.initialize(torch.nn.CrossEntropyLoss(), impl, hyper)
        sim, _ = obj._grad_fn(m, x, y)
        sim = {k: s.detach() for (k, _), s in zip(m.named_parameters(), sim)}
        d = diff_rel(upd, sim)
        print(f"  n={n:2d} B={B:2d} epochs={epochs} tau={tau:2d}  erro relativo = {d:.2e}  "
              f"{'OK' if d < 1e-4 else 'FALHOU'}")


def exact_frobenius(f, x):
    """Norma exata por camada: soma de ||J e_i||^2 sobre os pixels (um jvp por pixel)."""
    acc = None
    base = torch.zeros_like(x).flatten()
    for i in range(base.numel()):
        base.zero_()
        base[i] = 1
        _, jv = torch.func.jvp(f, (x,), (base.view_as(x),))
        sq = {k: t.detach().pow(2).sum() for k, t in jv.items()}
        acc = sq if acc is None else {k: acc[k] + sq[k] for k in acc}
    return {k: s.sqrt().item() for k, s in acc.items()}


def check_hutchinson():
    print("\n[3] Hutchinson x Frobenius exata (B=1; exata leva alguns minutos)")
    x, y = dados(1)
    for arch in ["lenet_sigmoid", "cnn"]:
        m = modelo(arch)
        p = {k: v.detach() for k, v in m.named_parameters()}

        def f(xx):
            loss = lambda q: torch.nn.functional.cross_entropy(  # noqa: E731
                torch.func.functional_call(m, q, (xx,)), y)
            return torch.func.grad(loss)(p)
        exata = exact_frobenius(f, x)
        print(f"  {arch}: erro relativo médio entre as camadas")
        for n_probes in [16, 64, 256]:
            est = layer_sensitivity(m, x, y, n_probes=n_probes)
            erros = [abs(est[k] - exata[k]) / exata[k] for k in exata]
            print(f"    n_probes={n_probes:3d}  médio={sum(erros) / len(erros):.3f}  máximo={max(erros):.3f}")


def check_idlg():
    print("\n[4] regra do iDLG em Δw (B=1, LeNet-sigmoide, 50 amostras)")
    for epochs in [1, 2, 5, 10]:
        certos = 0
        for s in range(50):
            x, y = dados(1, seed=s)
            m = modelo("lenet_sigmoid", seed=s)
            upd = local_train(build_copy(m), x, y, 1, epochs, 0.1)
            names = [k for k, _ in m.named_parameters()]
            certos += int(idlg_labels(upd, names, 1).item() == y.item())
        print(f"  tau={epochs:2d}  acerto do rótulo = {certos / 50:.0%}")


def check_resnet():
    """Separa as causas da diferença na ResNet-18: divergência, TF32 ou bug.

    - Se o erro some em float64 na CPU, a versão funcional está certa (não é bug).
    - Se some na GPU sem TF32, a causa é a precisão TF32 das convoluções.
    - ||Δw||/||w|| grande (>~1) indica que o treino explodiu e amplificou o arredondamento.
    """
    print("\n[5] diagnóstico da ResNet-18 (n=8, B=4)")
    casos = [  # (descrição, device, dtype, epochs, tf32)
        ("GPU fp32, TF32 padrão, tau=2", DEVICE, torch.float32, 1, None),
        ("GPU fp32, TF32 padrão, tau=6", DEVICE, torch.float32, 3, None),
        ("GPU fp32, sem TF32,    tau=6", DEVICE, torch.float32, 3, False),
        ("CPU fp64,              tau=6", torch.device("cpu"), torch.float64, 3, False),
    ]
    # O gia desliga o TF32 ao ser importado; "padrão" aqui é o padrão do PyTorch (ligado no cuDNN).
    tf32_orig = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = True
    x0, y0 = dados(8)
    for desc, dev, dtype, epochs, tf32 in casos:
        if dev.type == "cuda" and not torch.cuda.is_available():
            continue
        if tf32 is not None:
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = tf32
        x, y = x0.to(dev, dtype), y0.to(dev)
        m = modelo("resnet18").to(dev, dtype)
        a = local_train(build_copy(m), x, y, 4, epochs, 0.1)
        b = functional_local_update(m, x, y, 4, epochs, 0.1)
        w = {k: v.detach() for k, v in m.named_parameters()}
        escala = (sum(a[k].pow(2).sum() for k in a).sqrt() / sum(w[k].pow(2).sum() for k in w).sqrt()).item()
        print(f"  {desc}  erro relativo = {diff_rel(a, b):.2e}   ||Δw||/||w|| = {escala:.3f}")
        torch.backends.cudnn.allow_tf32 = True  # volta ao padrão do PyTorch para o próximo caso
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32_orig


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    if "--resnet" in sys.argv:  # só o diagnóstico da ResNet-18
        check_resnet()
        sys.exit()
    check_functional()
    check_breaching_multistep()
    check_idlg()
    check_hutchinson()
