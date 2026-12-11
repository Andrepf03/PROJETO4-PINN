# Projeto Prático 4 — Physics-Informed ML: PINN vs modelos só-dados no movimento de um projétil

Machine Learning, UBI, 2026/27 — André Fazendeiro (n.º 48191)

Comparei modelos que aprendem **só com dados** (regressão polinomial, spline e rede neuronal)
com uma **PINN** (Physics-Informed Neural Network) feita à mão em PyTorch, num projétil 2D
com gravidade e arrasto quadrático. Os dados são sintéticos, esparsos e com ruído.
A pergunta é: impor as leis físicas melhora a extrapolação e a estimação do arrasto?

## Requisitos

Python 3.10 ou mais recente, com:

```bash
pip install numpy scipy matplotlib torch
```

Versões usadas: numpy 2.5, scipy 1.18, matplotlib 3.11, torch 2.15 (corre só em CPU, não precisa de GPU).

## Como correr

Correr os scripts **por esta ordem**, todos a partir da pasta do projeto:

| # | Comando | O que faz | Tempo aprox. |
|---|---|---|---|
| 1 | `python simulate_projectile.py` | Simula a trajetória verdadeira e cria as observações de cada regime | < 1 s |
| 2 | `python classical_models.py` | Treina os baselines só-dados (polinomial, spline, rede) | ~15 s |
| 3 | `python pinn_projectile.py` | Treina a PINN com k conhecido (problema direto) | ~2 min |
| 4 | `python inverse_problem.py` | PINN com k desconhecido: estima o arrasto e extrapola | ~1 min |
| 5 | `python evaluation.py` | Comparação final, ablação de λ, ruído, resíduos da EDO | ~6 min |

Os tempos são num portátil normal (CPU). As pastas `data/` e `results/` são criadas automaticamente.

## Ficheiros de código

| Ficheiro | Conteúdo |
|---|---|
| `simulate_projectile.py` | EDO do projétil, simulação com `scipy.integrate.solve_ivp` (RK45) e geração dos regimes de observação |
| `classical_models.py` | Polinomial (grau 3), spline de suavização, rede só-dados t → (x, y); funções de avaliação (RMSE dentro/fora, alcance, altura máxima, tempo de voo) |
| `pinn_projectile.py` | Rede t → [x, y, vx, vy], resíduos da EDO com autograd, função de treino `train_pinn` |
| `inverse_problem.py` | Estimação do k = c/m com a PINN (e, para comparar, a partir do polinómio) |
| `evaluation.py` | Experiências finais do passo 5 |

## Parâmetros

**Física (valores verdadeiros):**

| Parâmetro | Valor |
|---|---|
| Gravidade g | 9,81 m/s² |
| Coeficiente de arrasto k = c/m | 0,01 m⁻¹ |
| Velocidade inicial v0 | 40 m/s |
| Ângulo de lançamento | 50° |
| Resultado: alcance / altura máxima / tempo de voo | 75,37 m / 29,93 m / 4,91 s |

Modelo de arrasto **quadrático**: dvx/dt = −k·|v|·vx, dvy/dt = −g − k·|v|·vy.

**Regimes de observação** (só posições x, y; ruído gaussiano):

| Regime | Pontos | Ruído σ | Janela observada |
|---|---|---|---|
| `dense_clean` | 100 | 0 m | voo completo |
| `sparse_noisy` | 15 | 2 m | voo completo |
| `early_window` | 15 | 0,5 m | primeiros 40% do voo (só a subida) |
| `gap` | 15 | 1 m | voo completo, sem pontos entre 35% e 75% |

Para a experiência de ruído: 15 pontos no voo completo, com σ ∈ {0; 0,5; 1; 2; 4} m.

**Modelos:**

| | Valor |
|---|---|
| Rede só-dados | MLP 3 camadas × 32 neurónios, tanh, Adam (lr 10⁻³), 4000 épocas |
| PINN | MLP 3 × 32, tanh, saídas [x, y, vx, vy], Adam (lr 10⁻³ → 10⁻⁴ com decaimento exponencial), 6000 épocas |
| Pontos de colocação | 200, uniformes em [0, 7] s |
| Peso da physics loss λ | 1 (ablação: 0; 0,01; 0,1; 1; 10; 100) |
| Problema inverso | k inicial = 0,05; aquecimento de 1000 épocas só com dados; lr do k 10× maior |
| Normalização | tempos / 5 s, posições / 50 m, velocidades / 20 m/s |

## Reprodutibilidade

- Seed **42** em todos os scripts (`numpy.random.default_rng(42)` para o ruído, `torch.manual_seed(42)` antes de cada treino).
- Correr duas vezes na mesma máquina dá exatamente os mesmos resultados.
- Entre máquinas ou sistemas operativos diferentes podem aparecer diferenças pequenas
  (na ordem das centésimas), por causa de arredondamentos do PyTorch. As conclusões não mudam.

## Ficheiros de saída esperados

`data/`
- `true_trajectory.npz` — trajetória verdadeira (500 pontos) e parâmetros
- `obs_<regime>.npz` — observações de cada um dos 4 regimes
- `obs_noise_<σ>.npz` — observações para os 5 níveis de ruído

`results/`

| Passo | Ficheiros |
|---|---|
| 1 | `step1_regimes.png`, `step1_summary.txt` |
| 2 | `step2_<regime>.png` (×4), `step2_metrics.csv`, `predictions_classical.npz` |
| 3 | `step3_<regime>.png` (×4), `step3_metrics.csv`, `step3_loss.png` |
| 4 | `step4_<regime>.png` (×4), `step4_k_evolution.png`, `step4_metrics.csv` |
| 5 | `step5_final_comparison.png`, `step5_final_metrics.csv`, `step5_lambda_ablation.png/.csv`, `step5_noise.png/.csv`, `step5_residuals.png/.csv` |

## Principais resultados

| | Rede só-dados | PINN (k desconhecido) |
|---|---|---|
| early_window: erro fora da janela | 15,2 m (nunca cai ao chão) | 2,1 m (alcance 71,8 m) |
| k estimado (verdadeiro 0,01) | — | 0,0096 a 0,0121 conforme o regime |
| Resíduo RMS da EDO (sparse_noisy) | 7,9 m/s² | 0,48 m/s² |
| RMSE com ruído σ = 4 m | 4,95 m | 2,21 m |

A PINN ajuda sobretudo na **extrapolação**, com **ruído alto** e na **estimação do arrasto**.
Com dados densos e limpos, ou com buracos curtos (regime `gap`), os modelos clássicos já
funcionam bem e são muito mais rápidos. Um peso de física demasiado alto (λ ≥ 10) faz a
PINN ignorar os dados e piora muito os resultados.

## Referência

M. Raissi, P. Perdikaris, G. E. Karniadakis (2019). *Physics-informed neural networks: A deep
learning framework for solving forward and inverse problems involving nonlinear partial
differential equations.* Journal of Computational Physics, 378, 686–707.
