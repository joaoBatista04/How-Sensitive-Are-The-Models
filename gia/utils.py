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


def experiment_units(cfg):
    """Unidades (config x ataque) de um YAML de experimento, na ordem fixa usada pelo --shard.

    Uma grade pode ter a chave `attack` (ex.: attack: [ig]) para rodar só esses ataques;
    sem ela, roda os de cfg["attacks"]. Unidades repetidas entre grades aparecem uma vez.
    Grades novas no fim do YAML não mudam os índices das unidades anteriores.
    """
    unidades, vistos = [], set()
    for c in expand(cfg["base"], cfg["grids"]):
        ataques = [c.pop("attack")] if "attack" in c else cfg["attacks"]
        proprio = c.pop("attack_cfg", None)  # grade com attack_cfg (calibração das iterações)
        for atk in ataques:
            c2 = {**c, "attack": atk, "experiment": cfg["experiment"],
                  "attack_cfg": proprio if proprio is not None
                  else cfg.get("attack_cfg", {}).get(atk, {})}
            chave = json.dumps(c2, sort_keys=True)
            if chave not in vistos:
                vistos.add(chave)
                unidades.append(c2)
    return unidades


def unit_seeds(c2, cfg):
    """Seeds dos trials de uma unidade, em ordem (até juntar cfg["min_targets"] alvos).

    Cada trial reconstrói n_local imagens (E3) ou B imagens (E1/E2, sem n_local)."""
    por_trial = c2.get("n_local") or c2["B"]
    n_rep = max(1, -(-cfg["min_targets"] // (por_trial * len(cfg["seeds"]))))
    return [seed * 1000 + rep for seed in cfg["seeds"] for rep in range(n_rep)]


def early_stop_reached(sucessos, cfg):
    """Parada antecipada: >= early_stop.min_targets alvos, todos sucesso ou todos falha."""
    early = cfg.get("early_stop")
    return bool(early) and len(sucessos) >= early["min_targets"] and len(set(sucessos)) == 1


def unit_remaining(c2, cfg, ssims, thr):
    """Seeds que ainda faltam rodar numa unidade, repassando a parada antecipada sobre o que
    já está em `ssims`. Lista vazia = unidade concluída. Supõe o pior caso (sem parada) para
    o que ainda não rodou."""
    sucessos = []
    seeds = unit_seeds(c2, cfg)
    for i, s in enumerate(seeds):
        tid = trial_id(c2, s)
        if tid not in ssims:
            return seeds[i:]
        if cfg.get("early_stop"):
            sucessos += [v > thr[c2["dataset"]] for v in ssims[tid]]
            if early_stop_reached(sucessos, cfg):
                return []
    return []


def trial_id(cfg, seed):
    texto = json.dumps({**cfg, "seed": seed}, sort_keys=True, default=str)
    return hashlib.md5(texto.encode()).hexdigest()[:12]


def done_ids(path):
    if not os.path.exists(path):
        return set()
    return set(pd.read_csv(path, usecols=["trial_id"])["trial_id"])


def done_ssims(*paths):
    """trial_id -> lista de SSIM (uma por imagem) dos trials já gravados nos CSVs.

    CSVs que não são de trials (ex.: results/e2_summary.csv, que cai no glob e2_*.csv) são
    ignorados."""
    colunas = ["trial_id", "ssim", "image_idx"]
    dfs = []
    for p in paths:
        if not os.path.exists(p):
            continue
        if not set(colunas) <= set(pd.read_csv(p, nrows=0).columns):
            print(f"(ignorando {p}: não é um CSV de trials)")
            continue
        dfs.append(pd.read_csv(p, usecols=colunas))
    if not dfs:
        return {}
    df = pd.concat(dfs).drop_duplicates(["trial_id", "image_idx"])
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
