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
    unidades, vistos = [], set()
    for c in expand(cfg["base"], cfg["grids"]):
        ataques = [c.pop("attack")] if "attack" in c else cfg["attacks"]
        proprio = c.pop("attack_cfg", None)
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
    por_trial = c2.get("n_local") or c2["B"]
    n_rep = max(1, -(-cfg["min_targets"] // (por_trial * len(cfg["seeds"]))))
    return [seed * 1000 + rep for seed in cfg["seeds"] for rep in range(n_rep)]


def early_stop_reached(sucessos, cfg):
    early = cfg.get("early_stop")
    return bool(early) and len(sucessos) >= early["min_targets"] and len(set(sucessos)) == 1


def unit_remaining(c2, cfg, ssims, thr):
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
    novo = pd.DataFrame(rows)
    if os.path.exists(path):
        antigo = pd.read_csv(path)
        if set(novo.columns) <= set(antigo.columns):
            novo.reindex(columns=antigo.columns).to_csv(path, mode="a", header=False, index=False)
            return
        novo = pd.concat([antigo, novo], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    novo.to_csv(path, index=False)
