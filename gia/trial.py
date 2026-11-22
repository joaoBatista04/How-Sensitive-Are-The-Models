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
from gia.fl import local_train
from gia.metrics import _lpips_net, image_metrics
from gia.models import build_model
from gia.utils import set_seed, trial_id

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_meta(cfg, X, y, xb, yb, seed):
    return dict(
        n=len(xb), B=cfg["B"], epochs=cfg["epochs"], lr=cfg["lr"],
        labels=yb, x_true=xb, shape=tuple(xb.shape[1:]), num_classes=int(y.max()) + 1,
        X_pool=X, y_pool=y, X_mean=dataset_mean(cfg["dataset"]), seed=seed,
    )


def run_trial(cfg, seed, image_dir=None):
    set_seed(seed)
    # Carrega o LPIPS antes do dataset: o carregamento tem um pico de RAM (~500 MB)
    # que, somado ao dataset, estoura máquinas com pouca memória.
    _lpips_net(str(DEVICE))
    X, y = load_dataset(cfg["dataset"])
    model = build_model(cfg["arch"], num_classes=int(y.max()) + 1).to(DEVICE)
    if cfg["round"] != 0:
        raise NotImplementedError("checkpoints do FL entram no E2")
    if cfg.get("dp_epsilon") is not None:
        raise NotImplementedError("DP entra no E3")

    xb, yb = pick_client_data(X, y, cfg, seed)
    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
    B, ep, lr = cfg["B"], cfg["epochs"], cfg["lr"]
    update = local_train(copy.deepcopy(model), xb, yb, B, ep, lr)
    meta = make_meta(cfg, X, y, xb, yb, seed)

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
                 attack_cfg=json.dumps(cfg.get("attack_cfg") or {}))
    return rows
