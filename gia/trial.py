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
from gia.fl import ckpt_dir, dp_params, local_train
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


def fl_config(cfg):
    """fl_config.json do treino FL correspondente, conferindo que a partição bate."""
    pasta = ckpt_dir(cfg)
    with open(os.path.join(pasta, "fl_config.json")) as f:
        fl = json.load(f)
    diferentes = [k for k in CHAVES_PARTICAO if fl.get(k) != cfg.get(k)]
    if diferentes:
        raise ValueError(f"partição do FL ({pasta}) difere da do ataque em {diferentes}")
    return pasta, fl


def checkpoint_path(cfg):
    return os.path.join(ckpt_dir(cfg), f"round_{int(cfg['round']):03d}.pt")


def checkpoint_ready(cfg):
    """A rodada 0 não usa checkpoint; as outras precisam do treino FL já feito."""
    return cfg["round"] == 0 or os.path.exists(checkpoint_path(cfg))


def load_round(model, cfg):
    """Carrega o modelo global da rodada cfg["round"] do treino FL correspondente."""
    fl_config(cfg)  # confere a partição
    model.load_state_dict(torch.load(checkpoint_path(cfg), map_location=DEVICE))


def load_dp(cfg):
    """Clipping e ruído da atualização atacada (None sem DP).

    O sigma (dp_sigma, ou dp_epsilon convertido) e os epsilons são calculados a partir da
    própria config do ataque (fl_rounds, n_local, B, epochs), então a rodada 0 não precisa de
    treino FL (varredura densa). Nas outras rodadas, confere que bate com o ruído usado no
    treino que gerou o checkpoint."""
    dp = dp_params({**cfg, "rounds": cfg.get("fl_rounds")})
    if dp is not None and cfg["round"] != 0:
        treino = fl_config(cfg)[1]["dp"]
        for k in ("noise_multiplier", "max_grad_norm", "delta"):
            if not math.isclose(treino[k], dp[k], rel_tol=1e-9):
                raise ValueError(f"DP do ataque difere da do treino FL em {k}: {dp[k]} x {treino[k]}")
    return dp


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
    xb, yb = pick_client_data(X, y, cfg, seed)
    return X, y, model, xb.to(DEVICE), yb.to(DEVICE)


def sensitivity_columns(model, xb, yb, cfg, seed, dp=None):
    """sens_*: gradiente da perda (mesma definição em todos os experimentos).
    usens_*: Δw; com DP, a parte determinística (clipping sem o ruído, que não depende de x)."""
    B, ep, lr = cfg["B"], cfg["epochs"], cfg["lr"]
    t0 = time.time()
    sens = layer_sensitivity(model, xb, yb, seed=seed)
    usens = update_sensitivity(model, xb, yb, B, ep, lr, seed=seed,
                               clip=dp["max_grad_norm"] if dp else None)
    return {**{f"sens_{k}": v for k, v in sens.items()},
            **{f"usens_{k}": v for k, v in usens.items()},
            "sens_time_s": time.time() - t0}


def run_trial(cfg, seed, image_dir=None, sensitivity=False):
    X, y, model, xb, yb = build_trial(cfg, seed)
    B, ep, lr = cfg["B"], cfg["epochs"], cfg["lr"]
    dp = load_dp(cfg)
    # Com DP, o ruído sai do gerador global, já fixado pela seed em build_trial.
    update = local_train(copy.deepcopy(model), xb, yb, B, ep, lr, dp)
    meta = make_meta(cfg, X, y, xb, yb, seed)
    # Antes do ataque, para garantir que é o modelo do servidor intocado. O atacante ignora a
    # DP (decisão do E3): simula SGD puro e compara com o Δw ruidoso.
    extra = sensitivity_columns(model, xb, yb, cfg, seed, dp) if sensitivity else {}
    if dp is not None:
        extra.update(noise_multiplier=dp["noise_multiplier"], max_grad_norm=dp["max_grad_norm"],
                     dp_delta=dp["delta"], dp_epsilon_total=dp["epsilon"],
                     dp_epsilon_round=dp["epsilon_round"])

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
