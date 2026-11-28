"""Carregamento dos datasets, partição Dirichlet e amostragem dos dados de um cliente.

Os datasets ficam guardados em uint8 (0-255) para caber na RAM; só as imagens
sorteadas viram float em [0, 1] (função to_float).
"""
import fcntl
import functools
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

DATA_DIR = "data"


def to_float(x):
    """uint8 (0-255) -> float em [0, 1]."""
    return x.float().div(255)


def _resize_uint8(X, size, chunk=5000):
    """X: uint8 (N, C, H, W) -> uint8 (N, 3, size, size), em pedaços para poupar RAM."""
    out = torch.empty((len(X), 3, size, size), dtype=torch.uint8)
    for i in range(0, len(X), chunk):
        x = to_float(X[i:i + chunk])
        if x.shape[-2:] != (size, size):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        out[i:i + chunk] = x.clamp(0, 1).mul(255).round().to(torch.uint8)  # 1 canal vira 3
    return out


@functools.lru_cache(maxsize=1)  # só o dataset da vez fica na RAM
def load_dataset(nome, size=32):
    """Devolve (X, y): X uint8 com formato (N, 3, size, size), y long."""
    # Trava de arquivo: com vários processos começando juntos, só um baixa o dataset e os
    # outros esperam (sem ela, o fetch_lfw_people quebra com FileExistsError ou corrompe).
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, f".{nome}.lock"), "w") as trava:
        fcntl.flock(trava, fcntl.LOCK_EX)
        try:
            return _load_dataset(nome, size)
        finally:
            fcntl.flock(trava, fcntl.LOCK_UN)


def _load_dataset(nome, size):
    if nome == "mnist":
        ds = torchvision.datasets.MNIST(DATA_DIR, train=True, download=True)
        X, y = ds.data.unsqueeze(1), ds.targets.long()
    elif nome == "cifar100":
        ds = torchvision.datasets.CIFAR100(DATA_DIR, train=True, download=True)
        X, y = torch.from_numpy(ds.data).permute(0, 3, 1, 2), torch.tensor(ds.targets).long()
    elif nome == "lfw":
        from sklearn.datasets import fetch_lfw_people
        lfw = fetch_lfw_people(data_home=DATA_DIR, min_faces_per_person=20, color=True)
        img = lfw.images if lfw.images.max() > 1 else lfw.images * 255
        X = torch.from_numpy(img).round().to(torch.uint8).permute(0, 3, 1, 2)
        y = torch.from_numpy(lfw.target).long()
    else:
        raise ValueError(f"dataset desconhecido: {nome}")
    return _resize_uint8(X.contiguous(), size), y


@functools.lru_cache(maxsize=1)
def dataset_mean(nome, size=32):
    """Imagem média do dataset, float (3, size, size) em [0, 1]."""
    X, _ = load_dataset(nome, size)
    soma = torch.zeros(X.shape[1:], dtype=torch.float64)
    for i in range(0, len(X), 1000):  # em pedaços pequenos para poupar RAM
        soma += X[i:i + 1000].sum(0, dtype=torch.float64)
    return (soma / (255 * len(X))).float()


def dirichlet_split(y, n_clients, alpha, seed=0):
    """Índices de cada cliente numa partição non-IID (Dirichlet por classe)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    clientes = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        props = rng.dirichlet(alpha * np.ones(n_clients))
        cortes = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, parte in enumerate(np.split(idx, cortes)):
            clientes[k] += parte.tolist()
    return [np.array(c, dtype=int) for c in clientes]


def train_test_split(y, test_frac, seed=0):
    """Índices (treino, teste), estratificados por classe. Sempre com seed=0."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    treino, teste = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = int(len(idx) * test_frac)
        teste += idx[:k].tolist()
        treino += idx[k:].tolist()
    return np.sort(treino), np.sort(teste)


def client_partition(y, cfg):
    """Índices (no dataset inteiro) de cada cliente do FL.

    Com cfg["test_frac"], só a parte de treino é particionada, e o FL e o ataque veem
    os mesmos clientes. Sem ele (E1), a partição cobre o dataset inteiro, como antes.
    """
    y = np.asarray(y)
    pool = train_test_split(y, cfg["test_frac"])[0] if cfg.get("test_frac") else np.arange(len(y))
    partes = dirichlet_split(y[pool], cfg["n_clients"], cfg["alpha"], seed=0)
    return [pool[p] for p in partes]


def client_data(X, y, idx, n, seed):
    """Sorteia n amostras (sem reposição) entre os índices idx. Devolve xb float em [0, 1]."""
    rng = np.random.default_rng(seed)
    escolhidos = torch.from_numpy(rng.choice(idx, size=n, replace=False))
    return to_float(X[escolhidos]), y[escolhidos]


def victim_client(y, cfg, seed):
    """Índice (na lista de client_partition) do cliente que o ataque com esta seed escolhe.

    O treino FL usa a mesma função para saber quem é a vítima (dp_scope: victim)."""
    n = cfg.get("n_local") or cfg["B"]
    validos = [k for k, c in enumerate(client_partition(y, cfg)) if len(c) >= n]
    if not validos:
        raise ValueError(f"nenhum cliente tem {n} amostras")
    return validos[np.random.default_rng(seed).integers(len(validos))]


def pick_client_data(X, y, cfg, seed):
    """Dados atacados: amostragem aleatória (alpha=None) ou de um cliente non-IID."""
    n = cfg.get("n_local") or cfg["B"]
    if cfg.get("alpha") is None:
        return client_data(X, y, np.arange(len(y)), n, seed)
    k = victim_client(y, cfg, seed)
    return client_data(X, y, client_partition(y, cfg)[k], n, seed)
