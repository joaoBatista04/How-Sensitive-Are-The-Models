# Passagem para o E3: o que foi decidido e implementado até o fim do E2

Resumo da conversa de planejamento e implementação do E2 (23–25/11/2026), para quem vai
implementar o E3. O plano geral está em `plan.md`, já atualizado com as decisões do E2. Este
arquivo junta o que **não** está óbvio no código: decisões, motivos, armadilhas e o estado atual.

## 1. Como trabalhar neste projeto

- **Não rode nada.** Nada de scripts, testes, `python` ou `pip` sem pedir. Escreva o código e
  entregue os comandos exatos para o João rodar. Um teste rodado na máquina WSL dele (3,7 GB de
  RAM) já travou o computador uma vez. Ler arquivos e usar `ls`/`grep`/`git` leve é ok.
- **Instale só dentro de `.venv`**, nunca no Python global.
- **Converse em português**, explique o porquê das decisões e confirme as que forem dele.
- **Regras de código** (seção "Visão geral" do `plan.md`): funções em vez de classes (exceto os
  modelos), YAML lido como `dict`, o breaching só em `gia/attacks.py`, uma linha de CSV por imagem
  reconstruída, arquivos curtos.
- **Máquinas.** São três GPUs, cada uma numa máquina diferente, sem sistema de arquivos
  compartilhado. Tudo sincroniza por git:

  | GPU | Velocidade relativa (1 processo) | Observações |
  |---|---|---|
  | RTX 5060 Ti | 1,0 | A mais rápida |
  | RTX 4090 | ~0,36 | ~2,8× mais lenta que a 5060 Ti. Provavelmente CPU ou outra carga, não a GPU. Aguenta 3 processos sem perder velocidade por processo. |
  | GTX 1650 Max-Q | ~0,15 | 4 GB de VRAM. É a máquina WSL. |

## 2. Estado do código (o que já existe)

| Arquivo | O que faz |
|---|---|
| `gia/__init__.py` | **Desliga o TF32** em todo o projeto. A 1650 não tem TF32, e a 4090/5060 o usavam por padrão, o que fazia a mesma config dar números diferentes conforme a GPU. |
| `gia/data.py` | `load_dataset`, com trava de arquivo (`fcntl`) para downloads simultâneos. Também `train_test_split` (estratificado, seed 0), `client_partition` (Dirichlet sobre a parte de treino quando há `test_frac`) e `pick_client_data` (usa `n_local` ou `B`). |
| `gia/models.py` | `lenet_sigmoid` (init uniforme ±0,5 do DLG), `cnn` e `resnet18` (GroupNorm, conv1 3×3, sem maxpool). |
| `gia/fl.py` | `local_train`: SGD sem embaralhar. **Ainda levanta `NotImplementedError` com `dp`.** Também tem `functional_local_update` (torch.func), `fedavg` (salva `round_XXX.pt` e `fl_config.json`, **não sobrescreve** checkpoints existentes, cuDNN determinístico), `ckpt_dir(dataset, arch, dp_epsilon)` → `checkpoints/<dataset>_<arch>[_dp<eps>]/` e `accuracy`. |
| `gia/attacks.py` | `dlg`, `idlg` e `ig` via breaching, mais as baselines `chance_*`. Com τ=1, passa `-Δw/lr` como gradiente. Com τ>1, usa o multi-step nativo do breaching (`local_hyperparams`: lr, steps, data_per_step, rótulos por passo), que compara direto com Δw e **exige `n % B == 0`**. O rótulo do iDLG é inferido por `idlg_labels` (regra do artigo sobre −Δw, repetida para as n imagens), não pelo breaching. |
| `gia/sensitivity.py` | Hutchinson com `torch.func.jvp` (16 probes): `layer_sensitivity` (gradiente da perda) e `update_sensitivity` (Δw inteiro), por camada e total. |
| `gia/metrics.py` | SSIM, PSNR, LPIPS, pareamento húngaro e `success_threshold(csv_e1) -> dict` por dataset. |
| `gia/trial.py` | `build_trial` (a seed é fixada **depois** de carregar o LPIPS e o dataset; ver §6). `load_round` confere se `n_clients`, `alpha` e `test_frac` do FL batem com o ataque. `run_trial(cfg, seed, image_dir, sensitivity)` grava as colunas `sens_*`, `usens_*`, `sens_time_s` e `gpu`. **Ainda levanta `NotImplementedError` se `dp_epsilon` não for None.** |
| `gia/utils.py` | `expand`, `experiment_units` (unidades config × ataque em ordem fixa; uma grade pode ter `attack: [...]`), `unit_seeds`, `early_stop_reached`, `unit_remaining`, `trial_id`, `done_ssims(*csvs)` (ignora CSVs que não são de trials) e `append_csv`. |
| `experiments/run.py` | Detalhado no §3. |
| `experiments/shard_plan.py` | Divide as unidades pendentes entre processos pelo custo estimado da calibração. Grava `plans/<proc>.txt` e imprime os comandos. O modelo de custo é `CUSTO` + `FATOR_ARCH`, e precisa de valores novos para o E3. |
| `experiments/train_fl.py` | Treina o FL de um YAML e grava `results/fl_accuracy.csv`. |
| `experiments/check.py` | Validações: Δw funcional em fp64, multi-step do breaching reproduz Δw, Hutchinson × exato, regra do iDLG. `--resnet` faz o diagnóstico de arredondamento. |
| `experiments/add_sensitivity.py` | Calcula a sensibilidade dos trials do E1 que o E2 reaproveita, sem rodar ataque. |
| `experiments/analyze.py` | Análise do E2: SSIM médio com IC 95% como métrica das figuras, taxa de sucesso com IC de Wilson na tabela, curvas e mapas de calor, e checagem de configs faltando. |

Todos os CSVs de resultado vão para o git (`results/*.csv`). Imagens e logs ficam locais. Os
checkpoints também vão para o git.

## 3. Infraestrutura de execução (vale para o E3)

- **Parada antecipada** (bloco `early_stop` no YAML): com ≥10 alvos todos sucesso ou todos falha,
  a unidade para. Senão, vai até `min_targets` (30). O limiar vem do `results/e1.csv`
  (LFW 0,532; CIFAR-100 0,314).
- **`--shard i,j,k/n`** ou **`--shard @plans/x.txt`**: o processo roda unidades inteiras
  (config × ataque), porque precisa ver todos os trials da unidade para decidir se para.
- **`--skip-from <csvs>`**: os trials que já estão nesses CSVs não rodam de novo e contam para a
  parada antecipada.
- **Um CSV por processo**, sempre. As colunas `sens_*` mudam com a arquitetura, e o `append_csv`
  reescreve o arquivo inteiro quando aparece coluna nova. Dois processos no mesmo CSV corrompem.
- **Nunca reordene nem edite as grades existentes de um YAML** que já rodou: os índices do
  `--shard` e os `trial_id` dependem delas. Acrescente grades no fim.
- **Fluxo:** calibrar em cada GPU, depois `shard_plan.py`, commit de `plans/`, `git pull` nas
  máquinas, `nohup ... &`, commit dos CSVs e, por fim, `analyze.py`.

## 4. Decisões tomadas (e por quê)

1. **1 seed, ≥30 alvos e parada antecipada com 10.** O sucesso é estocástico: no E1, a mesma
   config deu SSIM 0,03 com uma seed e 0,999 com outra. Por isso 1–2 reconstruções não bastam, e
   o E4 precisa de uma taxa por config.
2. **Limiar de sucesso por dataset:** p95 do SSIM das baselines de acaso do E1.
3. **Métrica principal das figuras: SSIM médio**, com a taxa de sucesso só na tabela. A métrica
   binária zerou 43 de 62 configs na 1ª rodada do E2 e escondia tudo. Além disso, o limiar por
   dataset torna a taxa incomparável entre LFW e CIFAR: com SSIM ≈ 0,39 nos dois, a taxa dava 4%
   contra 71%.
4. **iDLG fiel ao artigo (decisão "a" do João):** um único rótulo, repetido com B>1. Consequência:
   **com B>1 o iDLG dá 0% por construção** (28 de 28 células, SSIM ≤ 0,01). No E2, as células
   novas com B>1 não rodaram iDLG. **No E3 (B=32 e B=16), o iDLG vai falhar por esse motivo. Isso
   precisa ser decidido com o João antes** (§7).
5. **Modelo de ameaça:** servidor honesto-mas-curioso que conhece B, épocas e lr. É o cenário mais
   favorável ao atacante.
6. **Sensibilidade (`sens_*`, `usens_*`) em todo trial**, calculada antes do ataque. A Hutchinson
   foi validada: erro médio de 1–5% com 16 probes.
7. **Datasets e modelos:** sem MNIST (o João retirou). O CIFAR-100 entrou no E2. O DLG ficou só no
   E1. Sem B=64.
8. **FL do E2:** 4 clientes, todos por rodada, α=0,5, `test_frac` 0,2, B=16, 1 época, lr 0,1,
   30 rodadas. Checkpoints nas rodadas 5, 10, 15, 20 e 30. Os pontos B=1, τ=1, rodada 0 do E2 e a
   ResNet no CIFAR vêm do E1.

## 5. Resultados do E2 (resumo)

- **iDLG com B=1 é robusto a τ e ao treino:** SSIM entre 0,64 e 0,91 e 70–100% de sucesso para τ
  até 20 e rodadas até 30. Os passos locais sozinhos não protegem com B=1.
- **B é o fator dominante para o IG.** No CIFAR, rodada 0: SSIM 0,40 (B=1), 0,28 (B=4), 0,25 (8),
  0,15 (16) e 0,16 (32).
- **O treino FL aumenta o vazamento do IG** (conferido nas imagens). No CIFAR, com B=4, o SSIM vai
  de 0,28 a 0,61 (de 28% a 100%) entre a rodada 0 e a 30. Com B=32, de 0,16 a 0,42 (de 9% a 88%).
  No LFW, com B=1, de 0,39 a 0,57.
- **O efeito de τ no IG é pequeno e não monotônico**, com uma queda em τ=5 nos dois datasets.
- **A arquitetura importa:** a ResNet-18 resiste bem mais (iDLG 0–2%, IG 0–25%). A CNN fica no
  meio.
- **IG no LFW:** o SSIM fica ~0,37 com qualquer τ, mas a taxa de sucesso dá ~0 porque o limiar do
  LFW é alto (rostos parecidos entre si).

## 6. Armadilhas conhecidas

- **ResNet-18 com τ grande (o E3 cross-silo tem τ=20):** em fp32, a diferença entre `local_train`
  e `functional_local_update` cresce com τ. Com τ=6, ficou em ~1e-2 mesmo sem TF32, e em fp64
  bate em 3e-15. O ataque multi-step do breaching sofre do mesmo arredondamento, e o `usens` da
  ResNet também. Meça isso com τ=20 antes de confiar (`check.py --resnet`, ajustado para τ=20).
- **O custo do E3 pode explodir.** Na 5060 Ti, um trial do IG na ResNet com B=1 e τ=1 leva ~195 s.
  O cross-silo tem B=32, n_local=128 e τ=20, e o custo do multi-step cresce com τ (no E2 foi
  sublinear: ~7× de τ=1 para τ=10). **Calibre antes de fechar o YAML.** Os cortes em ordem estão no
  `plan.md` ("Orçamento computacional e riscos").
- **A 1650 tem 4 GB de VRAM.** A ResNet multi-step com 128 imagens e o jvp da sensibilidade
  provavelmente não cabem.
- **DP não existe ainda.** Falta o Opacus no `local_train`; `trial.py` e `local_train` levantam
  erro com DP. O Opacus não está no `requirements.txt`. A ResNet já usa GroupNorm por causa dele.
- **Com DP, o Δw atacado tem ruído**, mas o multi-step do breaching simula o treino sem ruído e sem
  clipping. É preciso decidir se o atacante modela o clipping.
- **Partição:** o `run_trial` confere se `n_clients`, `alpha` e `test_frac` do checkpoint batem com
  o ataque. O E3 usa 10 clientes (silo) e 100 (device), com YAMLs base próprios.
- **`ckpt_dir` usa só dataset, arquitetura e ε.** Silo (ResNet) e device (CNN) não colidem, mas dois
  perfis com a mesma arquitetura colidiriam.
- **Bug antigo do E1:** o LPIPS consumia o gerador aleatório no 1º trial de cada processo, então a
  inicialização daquele trial não corresponde à seed. Está corrigido a partir do E2. O E1 também
  rodou com TF32 na 4090 e sem TF32 na 1650 (diferença ~1e-3 no Δw de um passo).
- **Concorrência:** a trava de download já existe. Ainda assim, vários processos começando juntos
  numa máquina sem o dataset baixado é o caso a evitar.

## 7. Pendências e decisões em aberto

**Do E2:**
- Completar ou não as 60 células do iDLG com B>1 (~1 h de relógio). Recomendação: não completar,
  só explicar a hachura no artigo. O João ainda não respondeu.
- Confirmar a "Diferença máxima" que o retreino do FL imprimiu para as rodadas 10 e 30 (não foi
  reportada). Se for grande, as rodadas 5, 15 e 20 vêm de uma trajetória diferente.
- Rodar o `analyze.py` final e conferir que não falta nenhuma config.

**Para o E3, decidir com o João antes de implementar:**
1. **iDLG com B=32 e B=16:** manter a regra fiel ao artigo (0% garantido) ou usar uma estratégia de
   rótulo para batch do breaching?
2. **Orçamento:** calibrar o IG na ResNet com τ=20 e 128 imagens e escolher os cortes.
3. **DP:** integrar o Opacus ao `local_train` (`max_grad_norm` e `noise_multiplier` do checkpoint) e
   decidir se o atacante conhece o clipping e o ruído.
4. **Sensibilidade sob DP:** `update_sensitivity` usa `functional_local_update`, que não tem DP.
5. **Lista de rodadas:** `{0, 1, 2, 5, 10}` no plano. Os 8 treinos FL precisam salvar essas rodadas.
6. **Métrica e figuras:** seguir o E2 (SSIM principal, sucesso em tabela).

## 8. Decisões do E3 (25/11/2026, com o João)

- **Clientes:** no máximo 10 nos dois perfis (mesma partição: α=0,5, `test_frac` 0,2).
  Silo: ResNet-18, B=32, epochs=5, n_local=128 (τ=20), os 10 clientes por rodada.
  Device: CNN, B=16, epochs=2, n_local=32 (τ=4), 3 clientes por rodada (30%).
- **FL:** 50 rodadas nos dois perfis; checkpoints em {5, 10, 15, 30, 50}. Treinos na 4090.
- **DP:** DP-SGD feito à mão em `gia/fl.py` (clipping por amostra com `vmap`, mesma regra do
  Opacus), lotes fixos. O Opacus só faz a contabilidade (RDP), supondo que o cliente participa
  de todas as rodadas. δ=1e-5, C=1,0. O atacante ignora a DP (simula SGD puro).
- **A grade é definida por σ (`dp_sigma`), não por ε.** Mesmo com ε=65.536, o ruído ainda era
  8,6× o sinal no silo (σ·√d/B, d = nº de parâmetros), então a transição do ataque fica em
  σ ~0,001–0,1, onde o ε é astronômico. O ε continua sendo calculado e gravado.
- **Colunas de DP:** `noise_multiplier` (σ), `dp_epsilon_total` (50 rodadas),
  `dp_epsilon_round` (ε de uma única atualização), `max_grad_norm` e `dp_delta`.
- **Varredura densa** na rodada 0, sem treino FL (o σ sai da config do ataque, com `fl_rounds`):
  σ ∈ {0,001, 0,003, 0,01, 0,03, 0,1, 0,3, 1, 5} + sem DP (σ=5 ≈ ε 8). **Grade grossa:**
  5 níveis de σ escolhidos em torno da transição vista na varredura × rodadas {5, 10, 15, 30,
  50}, um treino FL por nível (`train_fl.py configs/fl_silo.yaml --set dp_sigma=...`).
- **"Seguro":** limiar fixo escolhido pelo João: config segura se o SSIM médio do ataque for
  ≤ 0,4 (o IC 95% vai junto na tabela). O "ε seguro" é o maior ε que ainda fica ≤ 0,4.
- **Ataques:** iDLG (fiel, 0% esperado com B>1) e IG. Iterações do IG: o menor número que
  estabiliza (calibrar).
- **Alvos:** `min_targets` 30 e `unit_seeds` conta `n_local` por trial, então 1 trial por
  config (128 alvos no silo, 32 no device), sempre o mesmo cliente (comparação pareada).
- **Sensibilidade:** `sens_*` com a mesma definição de sempre; `usens_*` com DP mede o DP-SGD
  sem o ruído (`clip`).
- **Máquinas dos ataques:** só a 5060 e a 4090.
- **Pendências do E2:** o iDLG com B>1 não será completado.
