"""Seeds, expansão das grades de configuração e gravação do CSV."""
import hashlib
import itertools
import json
import os
import random

import numpy as np
import pandas as pd
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def expand(base, grids):
    """Cada grade vira o produto cartesiano das suas listas, sobreposto à base.

    Configurações repetidas entre grades aparecem uma vez só.
    """
    configs, vistos = [], set()
    for grade in grids:
        chaves = list(grade)
        for valores in itertools.product(*(grade[k] for k in chaves)):
            c = {**base, **dict(zip(chaves, valores))}
            chave = json.dumps(c, sort_keys=True)
            if chave not in vistos:
                vistos.add(chave)
                configs.append(c)
    return configs


def trial_id(cfg, seed):
    texto = json.dumps({**cfg, "seed": seed}, sort_keys=True, default=str)
    return hashlib.md5(texto.encode()).hexdigest()[:12]


def done_ids(path):
    if not os.path.exists(path):
        return set()
    return set(pd.read_csv(path, usecols=["trial_id"])["trial_id"])


def done_ssims(path):
    """trial_id -> lista de SSIM (uma por imagem) dos trials já gravados no CSV."""
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, usecols=["trial_id", "ssim"])
    return df.groupby("trial_id")["ssim"].apply(list).to_dict()


def append_csv(rows, path):
    """Acrescenta linhas ao CSV. Se surgirem colunas novas, reescreve o arquivo com todas."""
    novo = pd.DataFrame(rows)
    if os.path.exists(path):
        antigo = pd.read_csv(path)
        if set(novo.columns) <= set(antigo.columns):
            novo.reindex(columns=antigo.columns).to_csv(path, mode="a", header=False, index=False)
            return
        novo = pd.concat([antigo, novo], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    novo.to_csv(path, index=False)
