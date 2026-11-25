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


def check_dp():
    """DP-SGD (E3) em fp64 na CPU, com modelos pequenos."""
    from gia.fl import _clipped_grad
    from gia.sensitivity import update_sensitivity
    print("\n[6] DP-SGD (n=8, B=4, epochs=2 -> tau=4, CPU fp64)")
    cpu = torch.device("cpu")
    x, y = dados(8)
    x, y = x.to(cpu, torch.float64), y.to(cpu)
    sem_ruido = lambda c: dict(max_grad_norm=c, noise_multiplier=0.0)  # noqa: E731
    for arch in ["cnn", "resnet18"]:
        m = modelo(arch).to(cpu, torch.float64)
        base = local_train(build_copy(m), x, y, 4, 2, 0.1)
        d1 = diff_rel(base, local_train(build_copy(m), x, y, 4, 2, 0.1, sem_ruido(1e9)))
        a = local_train(build_copy(m), x, y, 4, 2, 0.1, sem_ruido(0.5))
        d2 = diff_rel(a, functional_local_update(m, x, y, 4, 2, 0.1, clip=0.5))
        # clipping por amostra feito à mão, um gradiente de cada vez
        p = {k: v.detach() for k, v in m.named_parameters()}
        soma = None
        for i in range(4):
            mm = build_copy(m)
            torch.nn.functional.cross_entropy(mm(x[i:i + 1]), y[i:i + 1]).backward()
            g = {k: v.grad for k, v in mm.named_parameters()}
            f = min(1.0, 0.5 / (sum(t.pow(2).sum() for t in g.values()).sqrt().item() + 1e-6))
            soma = {k: f * g[k] for k in g} if soma is None else {k: soma[k] + f * g[k] for k in g}
        d3 = diff_rel({k: v / 4 for k, v in soma.items()}, _clipped_grad(m, p, x[:4], y[:4], 0.5))
        print(f"  {arch:9s} C=inf,sigma=0 x sem DP: {d1:.1e} {'OK' if d1 < 1e-10 else 'FALHOU'} | "
              f"C=0.5 x funcional: {d2:.1e} {'OK' if d2 < 1e-10 else 'FALHOU'} | "
              f"vmap x laço: {d3:.1e} {'OK' if d3 < 1e-10 else 'FALHOU'}")
    m = modelo("cnn").to(cpu, torch.float64)
    dp = dict(max_grad_norm=0.5, noise_multiplier=1.0)
    torch.manual_seed(1)
    r1 = local_train(build_copy(m), x, y, 4, 2, 0.1, dp)
    torch.manual_seed(1)
    r2 = local_train(build_copy(m), x, y, 4, 2, 0.1, dp)
    limpo = local_train(build_copy(m), x, y, 4, 2, 0.1, sem_ruido(0.5))
    print(f"  mesma seed -> mesmo Δw ruidoso: {'OK' if diff_rel(r1, r2) == 0 else 'FALHOU'} | "
          f"||ruído||/||Δw sem ruído|| = {diff_rel(limpo, r1):.2f}")
    s = update_sensitivity(m, x, y, 4, 2, 0.1, n_probes=2, clip=0.5)
    print(f"  usens com clipping (jvp passa pelo vmap): total = {s['total']:.3e}  "
          f"{'OK' if torch.isfinite(torch.tensor(s['total'])) else 'FALHOU'}")


def check_resnet_tau20():
    """Perfil silo do E3: ResNet-18, n=128, B=32, epochs=5 (tau=20), GPU, sem TF32.

    Compara o fp32 com uma referência em fp64 (mesma GPU) e com o multi-step do breaching,
    que é o que o ataque usa. Mede também tempo e memória de 1 probe da sensibilidade de Δw."""
    import time
    from breaching.attacks.auxiliaries.objectives import Euclidean
    from gia.sensitivity import update_sensitivity
    print("\n[7] ResNet-18 com tau=20 (n=128, B=32, epochs=5, GPU fp32 sem TF32)")
    n, B, ep, lr = 128, 32, 5, 0.1
    x, y = dados(n)
    m = modelo("resnet18")
    a = local_train(build_copy(m), x, y, B, ep, lr)
    b = functional_local_update(m, x, y, B, ep, lr)
    m64 = build_copy(m).double()
    ref = local_train(m64, x.double(), y, B, ep, lr)
    ref = {k: v.float() for k, v in ref.items()}
    tau = ep * (n // B)
    hyper = dict(lr=lr, steps=tau, data_per_step=B,
                 labels=[y[(t * B) % n:(t * B) % n + B] for t in range(tau)])
    obj = Euclidean()
    obj.initialize(torch.nn.CrossEntropyLoss(), OmegaConf.create(dict(mixed_precision=False)), hyper)
    sim, _ = obj._grad_fn(m, x, y)
    sim = {k: s.detach() for (k, _), s in zip(m.named_parameters(), sim)}
    w = {k: v.detach() for k, v in m.named_parameters()}
    escala = (sum(a[k].pow(2).sum() for k in a).sqrt() / sum(w[k].pow(2).sum() for k in w).sqrt()).item()
    cos = (sum((a[k] * sim[k]).sum() for k in a) /
           (sum(a[k].pow(2).sum() for k in a).sqrt() * sum(sim[k].pow(2).sum() for k in a).sqrt())).item()
    print(f"  local_train fp32 x fp64:      erro relativo = {diff_rel(ref, a):.2e}")
    print(f"  local_train x funcional fp32: erro relativo = {diff_rel(a, b):.2e}")
    print(f"  local_train x breaching fp32: erro relativo = {diff_rel(a, sim):.2e}  cosseno = {cos:.6f}")
    print(f"  ||Δw||/||w|| = {escala:.3f}")
    del b, ref, m64, sim
    for clip in [None, 1.0]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        update_sensitivity(m, x, y, B, ep, lr, n_probes=1, clip=clip)
        torch.cuda.synchronize()
        print(f"  usens, 1 probe, clip={clip}: {time.time() - t0:.1f} s, "
              f"pico de memória {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def dp_table():
    """Grade de sigma da varredura do E3: epsilon (50 rodadas e 1 rodada) e ruído/sinal."""
    import time
    from gia.fl import dp_params
    perfis = {"silo   (resnet18, n=128, B=32, ep=5)": ("resnet18", dict(n_local=128, B=32, epochs=5)),
              "device (cnn,      n=32,  B=16, ep=2)": ("cnn", dict(n_local=32, B=16, epochs=2))}
    print("\n[8] sigma -> epsilon (50 rodadas), epsilon de 1 rodada e ruído/sinal "
          "(delta=1e-5, cliente em todas as rodadas)")
    print("    ruído/sinal = sigma*sqrt(d)/B: norma do ruído sobre a norma máxima da média "
          "dos gradientes cortados (d = nº de parâmetros)")
    for nome, (arch, p) in perfis.items():
        d = sum(t.numel() for t in build_model(arch, C).parameters())
        print(f"  {nome}  d={d}")
        for sigma in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 5]:
            t0 = time.time()
            dp = dp_params(dict(p, rounds=50, dp_sigma=sigma))
            print(f"    sigma={sigma:<6g} eps={dp['epsilon']:10.4g}  "
                  f"eps_1_rodada={dp['epsilon_round']:10.4g}  "
                  f"ruído/sinal={sigma * d ** 0.5 / p['B']:8.2f}  ({time.time() - t0:.1f} s)",
                  flush=True)


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    if "--resnet" in sys.argv:  # só o diagnóstico da ResNet-18
        check_resnet()
        sys.exit()
    if "--dp" in sys.argv:  # E3: DP-SGD e tabela epsilon -> sigma (CPU, leve)
        check_dp()
        dp_table()
        sys.exit()
    if "--tau20" in sys.argv:  # E3: ResNet-18 do perfil silo (GPU, pesado)
        check_resnet_tau20()
        sys.exit()
    check_functional()
    check_breaching_multistep()
    check_idlg()
    check_hutchinson()
