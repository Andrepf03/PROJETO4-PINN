import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Parâmetros físicos (o "ground truth" que os modelos não conhecem)
# ---------------------------------------------------------------------------
G = 9.81            # aceleração da gravidade (m/s^2)
K_TRUE = 0.01       # coeficiente de arrasto k = c/m (1/m) -> é este que a PINN vai tentar estimar
V0 = 40.0           # velocidade inicial (m/s)
ANGLE_DEG = 50.0    # ângulo de lançamento (graus)

SEED = 42           

DATA_DIR = "data"
RESULTS_DIR = "results"


def projectile_ode(t, z, k=K_TRUE, g=G):
    """Lado direito da EDO: recebe o estado z = [x, y, vx, vy] e devolve dz/dt."""
    x, y, vx, vy = z
    speed = np.sqrt(vx**2 + vy**2)
    ax = -k * speed * vx
    ay = -g - k * speed * vy
    return [vx, vy, ax, ay]


def hit_ground(t, z, *args):
    """'Evento' para o solve_ivp: dá zero quando y = 0 (o projétil toca no chão)."""
    return z[1]
hit_ground.terminal = True    # pára a integração quando o evento acontece
hit_ground.direction = -1     # só conta quando y está a descer (não no lançamento)


def simulate(v0=V0, angle_deg=ANGLE_DEG, k=K_TRUE, g=G, n_points=500):
    """
    Simula a trajetória completa até ao impacto com o solve_ivp (método RK45,
    um Runge-Kutta adaptativo). Devolve uma malha densa de tempos e o estado
    nesses tempos, mais o tempo de voo.
    """
    angle = np.deg2rad(angle_deg)
    z0 = [0.0, 0.0, v0 * np.cos(angle), v0 * np.sin(angle)]

    # 1.ª integração: descobrir o tempo de voo (quando y volta a 0)
    sol = solve_ivp(projectile_ode, (0, 100), z0, args=(k, g),
                    events=hit_ground, rtol=1e-10, atol=1e-10)
    t_flight = sol.t_events[0][0]

    # 2.ª integração: avaliar a solução numa malha regular de 0 a t_flight
    t = np.linspace(0, t_flight, n_points)
    sol = solve_ivp(projectile_ode, (0, t_flight), z0, args=(k, g),
                    t_eval=t, rtol=1e-10, atol=1e-10)
    z = sol.y.T  # forma (n_points, 4): colunas x, y, vx, vy
    return t, z, t_flight


def trajectory_metrics(t, x, y):
    """Métricas físicas usadas para comparar modelos: alcance, altura máxima e tempo de voo."""
    return {
        "alcance_m": float(x[-1]),
        "altura_max_m": float(np.max(y)),
        "tempo_voo_s": float(t[-1]),
    }


def make_observations(t_true, z_true, n_obs, noise_std, t_min_frac=0.0, t_max_frac=1.0,
                      gap=None, rng=None):
    """
    Cria um conjunto de observações de POSIÇÃO (x, y) a partir da trajetória verdadeira.
      - n_obs:       número de pontos observados
      - noise_std:   desvio-padrão do ruído gaussiano (em metros)
      - t_min_frac, t_max_frac: janela observada, como fração do tempo de voo
      - gap:         (ini, fim) em fração do tempo de voo -> intervalo SEM observações
    Só observamos posições (como uma câmara faria); as velocidades ficam escondidas.
    """
    T = t_true[-1]
    t_obs = np.linspace(t_min_frac * T, t_max_frac * T, n_obs)
    if gap is not None:
        t_obs = t_obs[(t_obs < gap[0] * T) | (t_obs > gap[1] * T)]

    # interpolamos a trajetória densa (muito fina) para os tempos observados
    x_obs = np.interp(t_obs, t_true, z_true[:, 0])
    y_obs = np.interp(t_obs, t_true, z_true[:, 1])

    # juntamos ruído gaussiano
    x_obs = x_obs + rng.normal(0, noise_std, size=x_obs.shape)
    y_obs = y_obs + rng.normal(0, noise_std, size=y_obs.shape)
    return t_obs, x_obs, y_obs


# Definição dos regimes de treino (todos usam a MESMA trajetória verdadeira)
REGIMES = {
    # dados densos e limpos: o caso "fácil", serve de referência
    "dense_clean":  dict(n_obs=100, noise_std=0.0),
    # dados esparsos e ruidosos ao longo de todo o voo
    "sparse_noisy": dict(n_obs=15, noise_std=2.0),
    # só a janela inicial (primeiros 40% do voo): obriga a EXTRAPOLAR o resto
    "early_window": dict(n_obs=15, noise_std=0.5, t_max_frac=0.4),
    # intervalo sem observações no meio (entre 35% e 75% do voo)
    "gap":          dict(n_obs=25, noise_std=1.0, gap=(0.35, 0.75)),
}

# Níveis de ruído para a experiência de robustez (passo 5)
NOISE_LEVELS = [0.0, 0.5, 1.0, 2.0, 4.0]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1) trajetória verdadeira
    t_true, z_true, t_flight = simulate()
    metrics = trajectory_metrics(t_true, z_true[:, 0], z_true[:, 1])
    np.savez(os.path.join(DATA_DIR, "true_trajectory.npz"), t=t_true, z=z_true,
             g=G, k=K_TRUE, v0=V0, angle_deg=ANGLE_DEG)

    # trajetória SEM arrasto, só para mostrar que o arrasto importa
    t_vac, z_vac, _ = simulate(k=0.0)

    # 2) observações de cada regime
    obs = {}
    for name, cfg in REGIMES.items():
        t_o, x_o, y_o = make_observations(t_true, z_true, rng=rng, **cfg)
        obs[name] = (t_o, x_o, y_o)
        np.savez(os.path.join(DATA_DIR, f"obs_{name}.npz"), t=t_o, x=x_o, y=y_o, **{
            "noise_std": cfg["noise_std"]})

    # 3) observações para os vários níveis de ruído (esparsas, voo completo)
    for s in NOISE_LEVELS:
        t_o, x_o, y_o = make_observations(t_true, z_true, n_obs=15, noise_std=s, rng=rng)
        np.savez(os.path.join(DATA_DIR, f"obs_noise_{s}.npz"), t=t_o, x=x_o, y=y_o, noise_std=s)

    # 4) gráfico: trajetória verdadeira + observações de cada regime
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, (name, (t_o, x_o, y_o)) in zip(axes.ravel(), obs.items()):
        ax.plot(z_vac[:, 0], z_vac[:, 1], ":", color="gray", label="Sem arrasto (vácuo)")
        ax.plot(z_true[:, 0], z_true[:, 1], "k-", label="Trajetória verdadeira (k = 0.01)")
        ax.scatter(x_o, y_o, color="tab:red", s=18, zorder=3, label=f"Observações ({len(t_o)})")
        ax.set_title(f"Regime: {name}  (ruído σ = {REGIMES[name]['noise_std']} m)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_ylim(bottom=-5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Passo 1 — Trajetória verdadeira e observações por regime")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "step1_regimes.png"), dpi=150)
    plt.close(fig)

    # 5) resumo em texto
    lines = [
        "Parâmetros verdadeiros:",
        f"  g = {G} m/s^2, k = c/m = {K_TRUE} 1/m, v0 = {V0} m/s, ângulo = {ANGLE_DEG} graus, seed = {SEED}",
        "Métricas da trajetória verdadeira:",
        *[f"  {key} = {val:.2f}" for key, val in metrics.items()],
        f"  (sem arrasto o alcance seria {z_vac[-1, 0]:.2f} m)",
        "Regimes:",
        *[f"  {n}: {len(obs[n][0])} pontos, ruído {REGIMES[n]['noise_std']} m, "
          f"t observado em [{obs[n][0].min():.2f}, {obs[n][0].max():.2f}] s" for n in REGIMES],
    ]
    text = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "step1_summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
