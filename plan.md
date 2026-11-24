# Plano de implementação do TCC — Sensibilidade a ataques de inversão de gradiente em FL realista

Nov 22, 2026 · @João

## Visão geral

Todo o código se resume a uma única função, `run_trial(cfg, seed)`, que executa um ataque numa configuração e devolve linhas de resultado. Cada experimento (E1–E4) é só uma lista de configurações passada a essa função. Os ataques são DLG, iDLG e Inverting Gradients, e a pergunta de pesquisa é quanto os modelos são de fato sensíveis a inversão de gradiente em FL realista.

Regras do código, válidas para todo o projeto:

- **Um pacote (`gia/`) e uma pasta de scripts (`experiments/`).** Nada além disso.
- **Funções, não classes.** A única exceção são os modelos (`nn.Module`).
- **Sem frameworks extras.** Não use Flower, Hydra nem Lightning. Como tudo roda numa máquina só, um loop de FedAvg em PyTorch puro tem cerca de 40 linhas e é mais fácil de controlar que o Flower.
- **Configuração = YAML lido como `dict`.** Não crie classes de config.
- **O breaching só aparece em `gia/attacks.py`.** Se ele quebrar ou precisar ser trocado, só esse arquivo muda.
- **Um resultado = uma linha de CSV.** Cada imagem reconstruída gera uma linha, e toda análise é um `groupby` do pandas.
- **Arquivos curtos.** Se um módulo passar de \~150 linhas, é sinal de que está fazendo coisa demais.

## Estrutura do projeto

São oito módulos no pacote, três scripts e uma pasta de configurações. Os mesmos módulos servem aos quatro experimentos; o que muda entre eles é só o YAML.

```text
tcc-gia/
├── gia/                     # pacote reaproveitável
│   ├── data.py              # carregar dataset, partição Dirichlet, amostrar dados do cliente
│   ├── models.py            # LeNet-sigmoide, CNN, ResNet-18 + build_model(nome)
│   ├── fl.py                # local_train, fedavg, functional_local_update
│   ├── attacks.py           # run_attack(nome, ...): único arquivo que importa o breaching
│   ├── metrics.py           # SSIM, PSNR, LPIPS, pareamento húngaro, limiar de sucesso
│   ├── sensitivity.py       # sensibilidade por camada (Eq. 3) e da atualização Δw
│   ├── trial.py             # run_trial(cfg, seed): junta tudo acima
│   └── utils.py             # seed, expandir grade de configs, salvar CSV
├── experiments/
│   ├── train_fl.py          # treina o FL e salva um checkpoint por rodada
│   ├── run.py               # lê um YAML, roda run_trial em cada config, grava CSV
│   ├── check.py             # validações (Δw funcional, multi-step do breaching, Hutchinson, iDLG)
│   ├── add_sensitivity.py   # sensibilidade dos trials do E1 reaproveitados no E2
│   └── analyze.py           # tabelas, mapas de calor, correlações (E4)
├── configs/
│   ├── fl_*.yaml            # um por treino federado
│   ├── e1_baselines.yaml
│   ├── e2_relaxamento.yaml
│   └── e3_silo.yaml / e3_device.yaml
├── checkpoints/             # gerado por train_fl.py
├── results/                 # um CSV por experimento
└── environment.yml          # versões fixadas assim que tudo funcionar
```

O E4 não tem YAML próprio: ele só lê os CSVs do E2 e do E3, que já trazem a sensibilidade de cada configuração.

## Módulos em detalhe

Cada módulo expõe duas ou três funções. Os trechos abaixo são o núcleo de cada uma: o código final deve ficar perto disso.

### `gia/data.py`

- `load_dataset(nome, size=32) -> (X, y)`: tensores com X em \[0, 1\] e formato (N, 3, 32, 32). Use `@functools.lru_cache` para carregar uma vez só.
  - **LFW:** `sklearn.datasets.fetch_lfw_people(min_faces_per_person=20, color=True)` dá 62 pessoas e evita classes com 1 ou 2 fotos. Redimensione para 32×32 para manter o custo dos ataques igual ao do CIFAR-100. 64×64 fica como variação opcional, se sobrar GPU.
  - **MNIST e CIFAR-100:** `torchvision.datasets.MNIST` e `torchvision.datasets.CIFAR100`, usados só no E1. O MNIST é convertido para 3 canais e redimensionado para 32×32, para que os mesmos modelos sirvam a todos os datasets.
- `dirichlet_split(y, n_clients, alpha, seed) -> list[np.ndarray]`: índices de cada cliente. A partição é sempre feita com `seed=0`, para que todos os experimentos vejam os mesmos clientes.
- `client_data(X, y, idx, n, seed) -> (xb, yb)`: sorteia `n` amostras de um cliente.

```python
def dirichlet_split(y, n_clients, alpha, seed=0):
    rng = np.random.default_rng(seed)
    clientes = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        props = rng.dirichlet(alpha * np.ones(n_clients))
        cortes = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, parte in enumerate(np.split(idx, cortes)):
            clientes[k] += parte.tolist()
    return [np.array(c) for c in clientes]
```

### `gia/models.py`

- `build_model(nome, num_classes)` com três opções: `lenet_sigmoid` (a do DLG), `cnn` (a do artigo do SBSeg: 3 convoluções + 1 linear) e `resnet18`.
- A ResNet-18 usa **GroupNorm no lugar de BatchNorm** em todo o projeto. O motivo: o Opacus não aceita BatchNorm, e trocar a normalização só nos casos com DP criaria uma variável escondida no E3. `opacus.validators.ModuleValidator.fix(model)` faz a troca.

### `gia/fl.py`

Três funções, e a primeira é usada tanto no treino federado quanto para gerar a atualização atacada. Assim, o ataque vê exatamente o que um cliente real enviaria.

- `local_train(model, x, y, B, epochs, lr, dp=None) -> dict`: SGD local; devolve Δw = w\_depois − w\_antes. O número de passos é τ = epochs × ⌈n / B⌉. Com `dp`, envolve modelo e otimizador com o `PrivacyEngine` do Opacus (`max_grad_norm` e `noise_multiplier` fixos).
- `fedavg(cfg, ckpt_dir)`: o loop de rodadas. Sorteia clientes, chama `local_train`, faz a média de Δw ponderada por n\_k e salva `round_XXX.pt` nas rodadas pedidas.
- `functional_local_update(model, x, y, B, epochs, lr) -> dict`: a mesma atualização, escrita com `torch.func` para ser diferenciável em relação a x. Serve para a sensibilidade de Δw e, se preciso, como alternativa ao breaching no ataque com vários passos.

```python
def functional_local_update(model, x, y, B, epochs, lr):
    p0 = {k: v.detach() for k, v in model.named_parameters()}
    p = p0
    for _ in range(epochs):
        for i in range(0, len(x), B):              # mesma ordem que local_train
            xb, yb = x[i:i + B], y[i:i + B]
            loss = lambda q: F.cross_entropy(functional_call(model, q, (xb,)), yb)
            g = torch.func.grad(loss)(p)
            p = {k: p[k] - lr * g[k] for k in p}
    return {k: p[k] - p0[k] for k in p}
```

Teste obrigatório: sem DP e sem embaralhar os dados (os dois percorrem os minibatches na mesma ordem), `local_train` e `functional_local_update` devem dar o mesmo Δw (até erro numérico).

### `gia/attacks.py`

- `run_attack(nome, model, update, meta, attack_cfg) -> (x_rec, y_rec)`. `meta` contém n, B, epochs, lr. Cada ataque trata os rótulos como no artigo original: o DLG os otimiza junto com a imagem, o iDLG os extrai do gradiente e o Inverting Gradients os recebe.
- Nomes aceitos:
  - `dlg`, `idlg`, `ig`: traduzem `update` e `meta` para o formato que o breaching espera e chamam o ataque. Pelo que se sabe do breaching, o iDLG é o DLG com outra estratégia de rótulo (`label_strategy`); confirme em `breaching/config/attack` na semana 1.
  - `chance_noise`, `chance_mean`, `chance_class`: "ataques" falsos que devolvem ruído, a imagem média do dataset ou uma imagem aleatória da mesma classe. Com isso, a baseline de acaso passa pelo mesmo pipeline de métricas que os ataques reais.
- Nenhum outro arquivo importa o breaching.

### `gia/metrics.py`

- `image_metrics(x_rec, x_true, y_rec, y_true) -> list[dict]`: uma entrada por imagem com SSIM, PSNR, LPIPS e acerto do rótulo. Com B>1, primeiro pareia reconstruções e originais com `scipy.optimize.linear_sum_assignment` sobre a matriz de LPIPS.
- `success_threshold(csv_e1) -> dict[dataset, float]`: o limiar de sucesso é o percentil 95 do SSIM das baselines de acaso no E1, calculado separadamente para cada dataset. Uma reconstrução conta como sucesso se ficar acima dele.
- Bibliotecas: `torchmetrics` (SSIM, PSNR) e `lpips`.

### `gia/sensitivity.py`

A Eq. 3 pede a norma de Frobenius de um jacobiano enorme (parâmetros × pixels). Na ResNet-18 isso não cabe na memória, então use o estimador de Hutchinson. Ele só precisa de produtos jacobiano-vetor, que o `torch.func.jvp` calcula sem montar a matriz:

```latex
\|J\|_F^2 = \mathbb{E}_{v \sim \mathcal{N}(0, I)} \left[ \|J v\|_2^2 \right]
```

- `frobenius(f, x, n_probes=16) -> dict`: recebe qualquer função x → dicionário de tensores por camada e devolve a norma estimada por camada.
- `layer_sensitivity(model, x, y)`: `frobenius` aplicado ao gradiente da perda (a métrica do SBSeg).
- `update_sensitivity(model, x, y, B, epochs, lr)`: `frobenius` aplicado a `functional_local_update` (a versão proposta no E4).

```python
def frobenius(f, x, n_probes=16):
    acc = None
    for _ in range(n_probes):
        _, jv = torch.func.jvp(f, (x,), (torch.randn_like(x),))
        sq = {k: (t ** 2).sum() for k, t in jv.items()}
        acc = sq if acc is None else {k: acc[k] + sq[k] for k in acc}
    return {k: (s / n_probes).sqrt().item() for k, s in acc.items()}
```

Validação: na CNN pequena, compare o estimador com o jacobiano exato (`torch.autograd.functional.jacobian`) e reproduza a curva da Fig. 1a do SBSeg antes de confiar nos números.

### `gia/trial.py`

A peça central. Todos os experimentos chamam só isto:

```python
def run_trial(cfg, seed):
    set_seed(seed)
    X, y = load_dataset(cfg["dataset"])
    model = build_model(cfg["arch"], num_classes=int(y.max()) + 1)
    if cfg["round"] != 0:
        model.load_state_dict(torch.load(ckpt_path(cfg)))
    dp = load_dp_params(cfg)              # None ou (clip, noise_multiplier) do treino
    xb, yb = pick_client_data(X, y, cfg, seed)  # non-IID, ou aleatório no E1
    B, ep, lr = cfg["B"], cfg["epochs"], cfg["lr"]
    update = local_train(copy.deepcopy(model), xb, yb, B, ep, lr, dp)
    meta = make_meta(cfg, xb, yb)         # rótulos: cada ataque como no artigo original
    t0 = time.time()
    x_rec, y_rec = run_attack(cfg["attack"], model, update, meta, cfg["attack_cfg"])
    tempo = time.time() - t0
    sens = layer_sensitivity(model, xb, yb)
    usens = update_sensitivity(model, xb, yb, B, ep, lr)
    rows = image_metrics(x_rec, xb, y_rec, yb)
    for r in rows:
        r.update(cfg, seed=seed, time_s=tempo, n_classes_batch=len(yb.unique()),
                 **{f"sens_{k}": v for k, v in sens.items()},
                 **{f"usens_{k}": v for k, v in usens.items()})
    return rows
```

### `gia/utils.py`

- `set_seed(seed)`: fixa as seeds de `random`, NumPy e PyTorch.
- `expand(base, grids) -> list[dict]`: cada grade vira o produto cartesiano das suas listas (`itertools.product`) sobreposto à config base.
- `trial_id(cfg, seed) -> str`: hash da config. O `run.py` pula o que já estiver no CSV, então dá para interromper e retomar, e configurações repetidas entre grades rodam uma vez só.
- `append_csv(rows, path)`.

## Configuração e registro de resultados

Toda config de experimento tem o mesmo formato: uma `base` com os valores padrão, a lista de `attacks`, as `seeds` e as `grids` (varreduras). Cada grade varia uma ou duas chaves; o resto vem da base.

```yaml
# configs/e2_relaxamento.yaml
experiment: e2
attacks: [idlg, ig]        # DLG fica só no E1 (dominado pelo iDLG)
seeds: [0]
min_targets: 30            # imagens-alvo mínimas por config
attack_cfg:
  idlg: {iterations: 300}
  ig:   {iterations: 10000}  # igual ao E1, para comparar os dois experimentos
base:
  dataset: lfw
  arch: lenet_sigmoid      # referência idealizada
  round: 0
  B: 1
  epochs: 1                # no E2, n = B, então τ = epochs
  alpha: 0.5               # Dirichlet; null = amostragem aleatória (só no E1)
  n_clients: 4             # mesma partição do treino FL (no E1 era 20; irrelevante com n=1)
  test_frac: 0.2           # idem: 20% de cada classe fica de fora para a acurácia do FL
  lr: 0.1
  dp_epsilon: null
# O ponto base (B=1, τ=1, rodada 0) de cada dataset e a ResNet-18 no CIFAR-100
# não rodam de novo: vêm do e1.csv (mesma config de ataque).
grids:
  - {dataset: [lfw, cifar100], B: [4, 16], epochs: [1, 2, 5, 10]}  # mapa B × τ
  - {dataset: [lfw, cifar100], B: [4, 16], round: [10, 30]}        # mapa B × rodada
  - {dataset: [lfw, cifar100], round: [10, 30]}                    # linha B=1 do mapa B × rodada
  - {dataset: [lfw, cifar100], arch: [cnn]}
  - {dataset: [lfw], arch: [resnet18]}
```

O `run.py` inteiro cabe em poucas linhas:

```python
cfg = yaml.safe_load(open(args.config))
feitos = done_ids(args.out)                      # trial_ids já no CSV
for c in expand(cfg["base"], cfg["grids"]):
    for atk in cfg["attacks"]:
        for seed in cfg["seeds"]:
            c2 = {**c, "attack": atk, "experiment": cfg["experiment"]}
            n_rep = max(1, ceil(cfg["min_targets"] / (c2["B"] * len(cfg["seeds"]))))
            for rep in range(n_rep):
                s = seed * 1000 + rep
                if trial_id(c2, s) in feitos:
                    continue
                append_csv(run_trial(c2, s), args.out)
```

Com B=1, o laço `rep` repete o ataque até juntar 50 imagens. Com B=64, uma rodada por seed já basta.

### Colunas do CSV (uma linha por imagem reconstruída)

| Grupo | Colunas |
| --- | --- |
| Identificação | `trial_id`, `experiment`, `attack`, `seed`, `image_idx` |
| Configuração | `dataset`, `arch`, `round`, `B`, `epochs`, `tau`, `alpha`, `dp_epsilon`, `profile` |
| Qualidade | `ssim`, `psnr`, `lpips`, `label_correct` |
| Sensibilidade | `sens_<camada>` (gradiente), `usens_<camada>` (Δw) |
| Contexto | `n_classes_batch`, `time_s`, `gpu` (a partir do E2, para comparar tempos entre máquinas) |

O sucesso (SSIM acima do limiar do E1) não é gravado: é calculado no `analyze.py`. Assim, mudar o limiar não exige rodar nada de novo.

### Configs de treino federado

Os `configs/fl_*.yaml` têm `dataset`, `arch`, `alpha`, `n_clients`, `clients_per_round`, `rounds`, `B`, `epochs`, `n_local`, `lr`, `dp` e `save_rounds`. Com DP, o `train_fl.py` calcula o `noise_multiplier` para o ε pedido (`opacus.accountants.utils.get_noise_multiplier`) e o salva junto do checkpoint. O `run_trial` lê esse mesmo valor, para que a atualização atacada tenha o ruído do treino.

## Experimentos E1–E4

Os quatro experimentos usam os mesmos três scripts. Apenas E2 e E3 precisam de checkpoints treinados: tudo que acontece na rodada 0 usa o modelo recém-inicializado (determinístico pela seed), sem treino.

### Treinos federados necessários

| Config | Usado em | Dataset e arquitetura | DP (ε) | Rodadas salvas |
| --- | --- | --- | --- | --- |
| `fl_lenet_lfw.yaml` | E2 (eixo rodada) | LFW, LeNet-sigmoide, 4 clientes | nenhum | 10, 30 (final) |
| `fl_lenet_cifar100.yaml` | E2 (eixo rodada) | CIFAR-100, LeNet-sigmoide, 4 clientes | nenhum | 10, 30 (final) |
| `fl_silo_{none,8,3,1}.yaml` | E3 cross-silo | LFW, ResNet-18 (GroupNorm) | nenhum, 8, 3, 1 | 1, 2, 5, 10, final |
| `fl_device_{none,8,3,1}.yaml` | E3 cross-device | LFW, CNN | nenhum, 8, 3, 1 | 1, 2, 5, 10, final |

São 10 treinos no total. O `train_fl.py` também grava a acurácia de teste do modelo global por rodada em `results/fl_accuracy.csv`, que é o eixo de utilidade da QP4.

### E1: baselines

- **Config:** `e1_baselines.yaml`, com `attacks: [dlg, idlg, ig, chance_noise, chance_mean, chance_class]` e duas grades:
  - `{dataset: [lfw]}`: a referência idealizada no LFW (LeNet-sigmoide, B=1, τ=1, rodada 0).
  - `{dataset: [cifar100], alpha: [null], arch: [lenet_sigmoid, resnet18]}`: validação contra a literatura, com amostragem aleatória. Os artigos do DLG e do iDLG usam CIFAR-100 com LeNet, então dá para comparar diretamente com eles. O MNIST foi retirado por ser pouco relevante para o trabalho. O Inverting Gradients reporta seus resultados sobretudo em CIFAR-10 e ImageNet com ResNet-18; para ele, a validação aqui é só qualitativa.
- **Saída:** `results/e1.csv`, o limiar de sucesso (`success_threshold`) e a Tabela 1 do artigo.
- **Critério de pronto:** os números do DLG e do iDLG no MNIST e no CIFAR-100 ficam na mesma faixa dos artigos originais, e o Inverting Gradients produz reconstruções reconhecíveis no caso idealizado. Se não ficarem, há erro de implementação, e nada adiante deve rodar antes de corrigi-lo.

### E2: relaxamento das premissas

- **Config:** `e2_relaxamento.yaml` (exemplo completo na seção anterior). São 16 configurações no LFW e 15 no CIFAR-100, × 2 ataques (iDLG, IG), 1 seed, ≥30 alvos por config.
- **Datasets:** LFW e CIFAR-100, para mostrar que as tendências não são acaso do dataset. **Arquiteturas:** LeNet-sigmoide, CNN e ResNet-18.
- **Como τ é controlado:** o cliente tem exatamente B imagens (todas são alvos) e faz `epochs` passos sobre elas. Assim, τ muda sem mudar a quantidade de dados a reconstruir.
- **Mapa B × τ:** B ∈ {1, 4, 8, 16, 32} × τ ∈ {1, 2, 5, 10, 15, 20}, completo (a 1ª rodada tinha só B ∈ {1, 4, 16} × τ ∈ {1, 2, 5, 10} sem a linha B=1, e o eixo τ ficou sem informação porque B=4 já estava no piso). O B=64 saiu porque a falha ali é garantida.
- **Mapa B × rodada:** B ∈ {1, 4, 8, 16, 32} × rodada ∈ {0, 5, 10, 15, 20, 30}, com o FL treinado por 30 rodadas.
- **iDLG com B>1:** a regra de rótulo repete um rótulo só, então o resultado é 0% por construção (confirmado na 1ª rodada). Nas células novas com B>1, o iDLG só roda em τ=1 e rodada 0 (curva de B).
- **Métrica das figuras:** SSIM médio com IC 95%; a taxa de sucesso fica na tabela. Binária, ela zerava 43 das 62 configs da 1ª rodada, e o limiar por dataset a torna incomparável entre LFW e CIFAR-100.
- **Achado da 1ª rodada (conferido nas imagens):** no CIFAR-100, o IG vaza mais em modelos treinados (B=16: 0% na rodada 0, 100% na rodada 30, com reconstruções reconhecíveis).
- **Reaproveitamento do E1:** o ponto B=1, τ=1, rodada 0 da LeNet (LFW e CIFAR-100) e a ResNet-18 no CIFAR-100. No CIFAR o E1 usou α=null, o que não importa com n=1.
- **Treino FL do eixo rodada:** 4 clientes (Dirichlet α=0.5, seed 0), os 4 participando de toda rodada, B=16, 1 época sobre todos os dados locais, lr=0.1, 30 rodadas. A LeNet-sigmoide deve ficar com acurácia baixa no CIFAR-100 (~10–20%). Isso não atrapalha, porque o E2 só precisa de pesos treinados.
- **Modelo de ameaça:** servidor honesto-mas-curioso que conhece B, épocas e lr do cliente, porque é ele quem os define. É o cenário mais favorável ao atacante, e o artigo diz isso.
- **Rótulos do iDLG com B>1:** mantém a estratégia original do artigo (exata só com B=1) e grava `label_correct`. Trocar por uma estratégia de batch misturaria o efeito de B com uma mudança de método.
- **Sucesso:** limiar por dataset (p95 do SSIM das baselines de acaso do E1 naquele dataset).
- **Parada antecipada:** cada config começa com 10 alvos. Se forem 10/10 sucessos ou 0/10, ela para ali (0/10 dá taxa < ~28% com 95% de confiança). Se o resultado for misto, vai até 30. Toda config continua com uma taxa de sucesso medida, então o E2 segue quantitativo e o E4 tem a base dele. Para isso, o `--shard` divide unidades inteiras (config × ataque) entre os processos.
- **Estatística:** com 30 alvos, o erro-padrão da taxa de sucesso chega a ~9 p.p. As figuras levam intervalos de confiança de Wilson (o bootstrap colapsaria em [0, 0] nas configs paradas com 0/10).
- **Orçamento:** ~56 h de máquina, supondo custo linear em τ, distribuídas entre a 4090, a 5060 e a 1650 com `--shard` desigual. Antes de rodar, faça a calibração: IG com τ=5, IG com τ=10, iDLG com τ=5 e IG com B=16, em cada GPU.
- **Saída:** `results/e2.csv`, uma figura com as curvas de um fator por vez (um painel por variável, uma linha por ataque) e uma figura com 8 mapas de calor (B × τ e B × rodada, para cada ataque e cada dataset).

### E3: perfis realistas, com e sem DP

- **Configs:** dois arquivos, porque cada perfil tem uma base diferente.
  - `e3_silo.yaml`: ResNet-18, B=32, epochs=5, n\_local=128 (τ=20), 10 clientes.
  - `e3_device.yaml`: CNN, B=16, epochs=2, n\_local=32 (τ=4), 100 clientes.
  - Nos dois, a grade `{dp_epsilon: [null, 8, 3, 1], round: [0, 1, 2, 5, 10]}`.
- **Tamanho:** 2 perfis × 20 configurações × 3 ataques. O atacante reconstrói todas as n\_local imagens do cliente, então uma execução por seed já passa de 50 alvos.
- **Saída:** `results/e3_*.csv`. Duas figuras: o sucesso por rodada (uma linha por ε) e o gráfico privacidade × utilidade (sucesso no melhor rodada para o atacante contra a acurácia final de `fl_accuracy.csv`). Também a grade de exemplos visuais: 3 ataques × (idealizado, realista, realista + DP).

### E4: a sensibilidade prevê o sucesso?

- **Sem rodar nada novo:** as colunas `sens_*` e `usens_*` já estão nos CSVs do E2 e do E3.
- **No `analyze.py`:** agrupe por configuração e ataque (taxa de sucesso, SSIM médio, sensibilidade média por camada) e calcule a correlação de Spearman (`scipy.stats.spearmanr`). Faça isso separadamente para a sensibilidade do gradiente e para a de Δw, no E2 e no E3.
- **Saída:** uma tabela de correlações (camada × métrica × experimento) e um gráfico de dispersão sensibilidade × sucesso, colorido pela variável que mudou. Esse gráfico mostra diretamente se a métrica é cega a B e τ.

## Ordem de implementação

Implemente nesta ordem e só avance quando o critério de pronto da etapa for cumprido. As semanas são relativas; quando a data de entrega estiver definida, dá para encaixá-las no calendário.

1. **Semana 1: ambiente e reconhecimento do breaching.** Crie o ambiente, instale o breaching a partir do GitHub e rode o `minimal_example.py`. Anote o formato exato dos objetos que o ataque recebe (atualização e metadados) e como o iDLG e a atualização com vários passos são configurados. Escreva `data.py` e `models.py`.
   - *Pronto quando:* o DLG reconstrói uma imagem do MNIST com B=1 na LeNet-sigmoide.
2. **Semana 2: pipeline do ataque.** Escreva `attacks.py` (incluindo as baselines de acaso), `metrics.py`, `utils.py`, `trial.py` (ainda sem sensibilidade) e `run.py`.
   - *Pronto quando:* o E1 roda de ponta a ponta, gera o CSV e reproduz a faixa de resultados dos artigos originais. Fixe as versões no `environment.yml`.
3. **Semana 3: treino federado.** Escreva `fl.py` e `train_fl.py`.
   - *Pronto quando:* a acurácia de teste sobe ao longo das rodadas, e `local_train` e `functional_local_update` dão o mesmo Δw no teste sem DP.
4. **Semana 4: sensibilidade.** Escreva `sensitivity.py` e ligue-o ao `trial.py`.
   - *Pronto quando:* o estimador bate com o jacobiano exato na CNN pequena e a curva da Fig. 1a do SBSeg é reproduzida.
5. **Semanas 5–6: E2.** Rode `train_fl.py` com `fl_lenet_lfw.yaml` e depois o E2. Enquanto ele roda, escreva o `analyze.py` com as curvas e os mapas de calor.
6. **Semanas 6–8: DP e E3.** Adicione o Opacus ao `local_train`, rode os 8 treinos do E3 e depois os dois perfis do E3.
7. **Semana 9: E4 e figuras finais.** Correlações, gráfico de dispersão e a grade de exemplos visuais.
8. **Semana 10 em diante: escrita do artigo.** As seções de método podem começar já na semana 5, enquanto o E2 roda.

## Orçamento computacional e riscos

O custo dominante é o Inverting Gradients no E3, porque ali o ataque precisa simular τ passos locais a cada iteração e reconstruir todas as imagens do cliente. Meça o tempo por ataque no E1 e faça a conta antes do E2:

```latex
T_{total} = \sum_{\text{configs}} \; n_{ataques} \times n_{seeds} \times n_{rep} \times t_{ataque}
```

Se a conta não fechar, corte nesta ordem: (1) iterações do ataque, depois de verificar num subconjunto que a qualidade já estabilizou; (2) a rodada 2 e o ε=8 no E3; (3) o mapa B × rodada no E2. Nunca reduza o número de imagens-alvo abaixo de 50 por configuração.

| Risco | Efeito | Mitigação |
| --- | --- | --- |
| Breaching incompatível com o PyTorch atual (última versão no PyPI é de fev/2022) | Semana 1 travada | Ambiente isolado; fixar versões que funcionem no `environment.yml` |
| Formato da atualização com vários passos difícil de encaixar no breaching | E2 (eixo τ) e E3 bloqueados | Resolver na semana 1. Plano B: implementar o Inverting Gradients com `functional_local_update` (perda de cosseno + variação total), só em `attacks.py` |
| Opacus não aceita BatchNorm | ResNet-18 não treina com DP | GroupNorm na ResNet-18 em todos os experimentos (já previsto em `models.py`) |
| Extração de rótulos do iDLG só funciona com B=1 | iDLG erra os rótulos com B>1 | Esperado e mantido de propósito (fiel ao artigo); reportar `label_correct` |
| TF32 ligado por padrão na 4090/5060, ausente na 1650 | Mesma config dá números diferentes conforme a GPU; na ResNet-18 o arredondamento cresce com τ | TF32 desligado em `gia/__init__.py` a partir do E2 (o E1 rodou com o padrão) |
| Breaching incompatível com PyTorch ≥ 2.7 (exigido pela RTX 5060) | E2 roda só na 4090 e na 1650 (~+50% de tempo de relógio) | Testar o ambiente na 5060 antes da calibração |
| E3 cross-silo caro demais (128 imagens, τ=20) | E3 não termina a tempo | Cortes acima; em último caso, reduzir n\_local para 64 e dizer isso no artigo |
| Memória no `update_sensitivity` com τ grande | Estouro de GPU | Menos `n_probes` (ex.: 4) só nesses casos, registrando o valor usado |
