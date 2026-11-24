"""run_trial(cfg, seed): executa um ataque numa configuração e devolve as linhas do CSV."""
import copy
import json
import math
import os
import time

import torch
import torchvision

from gia.attacks import run_attack
from gia.data import dataset_mean, load_dataset, pick_client_data
from gia.fl import ckpt_dir, local_train
from gia.metrics import _lpips_net, image_metrics
from gia.models import build_model
from gia.sensitivity import layer_sensitivity, update_sensitivity
from gia.utils import set_seed, trial_id

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
# Chaves que definem a partição dos clientes: precisam ser iguais no FL e no ataque.
CHAVES_PARTICAO = ("n_clients", "alpha", "test_frac")


def make_meta(cfg, X, y, xb, yb, seed):
    return dict(
        n=len(xb), B=cfg["B"], epochs=cfg["epochs"], lr=cfg["lr"],
        labels=yb, x_true=xb, shape=tuple(xb.shape[1:]), num_classes=int(y.max()) + 1,
        X_pool=X, y_pool=y, X_mean=dataset_mean(cfg["dataset"]), seed=seed,
    )


def load_round(model, cfg):
    """Carrega o modelo global da rodada cfg["round"] do treino FL correspondente."""
    pasta = ckpt_dir(cfg["dataset"], cfg["arch"], cfg.get("dp_epsilon"))
    with open(os.path.join(pasta, "fl_config.json")) as f:
        fl = json.load(f)
    diferentes = [k for k in CHAVES_PARTICAO if fl.get(k) != cfg.get(k)]
    if diferentes:
        raise ValueError(f"partição do FL ({pasta}) difere da do ataque em {diferentes}")
    path = os.path.join(pasta, f"round_{int(cfg['round']):03d}.pt")
    model.load_state_dict(torch.load(path, map_location=DEVICE))


def build_trial(cfg, seed):
    """Modelo do servidor e dados do cliente atacado, determinísticos pela seed."""
    # Carrega o LPIPS antes do dataset: o carregamento tem um pico de RAM (~500 MB)
    # que, somado ao dataset, estoura máquinas com pouca memória.
    _lpips_net(str(DEVICE))
    X, y = load_dataset(cfg["dataset"])
    # A seed é fixada só agora: o LPIPS consome o gerador aleatório na primeira vez que é
    # carregado, e isso mudaria a inicialização do modelo só no primeiro trial do processo.
    set_seed(seed)
    model = build_model(cfg["arch"], num_classes=int(y.max()) + 1).to(DEVICE)
    if cfg["round"] != 0:
        load_round(model, cfg)
    if cfg.get("dp_epsilon") is not None:
        raise NotImplementedError("DP entra no E3")
    xb, yb = pick_client_data(X, y, cfg, seed)
    return X, y, model, xb.to(DEVICE), yb.to(DEVICE)


def sensitivity_columns(model, xb, yb, cfg, seed):
    B, ep, lr = cfg["B"], cfg["epochs"], cfg["lr"]
    t0 = time.time()
    sens = layer_sensitivity(model, xb, yb, seed=seed)
    usens = update_sensitivity(model, xb, yb, B, ep, lr, seed=seed)
    return {**{f"sens_{k}": v for k, v in sens.items()},
            **{f"usens_{k}": v for k, v in usens.items()},
            "sens_time_s": time.time() - t0}


def run_trial(cfg, seed, image_dir=None, sensitivity=False):
    X, y, model, xb, yb = build_trial(cfg, seed)
    B, ep, lr = cfg["B"], cfg["epochs"], cfg["lr"]
    update = local_train(copy.deepcopy(model), xb, yb, B, ep, lr)
    meta = make_meta(cfg, X, y, xb, yb, seed)
    # Antes do ataque, para garantir que é o modelo do servidor intocado.
    extra = sensitivity_columns(model, xb, yb, cfg, seed) if sensitivity else {}

    t0 = time.time()
    x_rec, y_rec = run_attack(cfg["attack"], model, update, meta, cfg.get("attack_cfg"))
    tempo = time.time() - t0

    tid = trial_id(cfg, seed)
    if image_dir:  # original em cima, reconstrução embaixo
        os.makedirs(image_dir, exist_ok=True)
        grade = torch.cat([xb.cpu(), x_rec.cpu()])
        torchvision.utils.save_image(grade, os.path.join(image_dir, f"{tid}_{cfg['attack']}.png"),
                                     nrow=len(xb))

    rows = image_metrics(x_rec, xb, y_rec, yb)
    for r in rows:
        r.update(cfg, trial_id=tid, seed=seed, time_s=tempo,
                 tau=ep * math.ceil(len(xb) / B), n_classes_batch=len(yb.unique()),
                 attack_cfg=json.dumps(cfg.get("attack_cfg") or {}), **extra)
        if sensitivity:  # a coluna gpu só entra a partir do E2, para não reescrever o e1.csv
            r["gpu"] = GPU
    return rows
