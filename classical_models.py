import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
import torch
import torch.nn as nn

from simulate_projectile import REGIMES, DATA_DIR, RESULTS_DIR

SEED = 42

# Escalas fixas para normalizar (as redes treinam melhor com números perto de 1).
# São valores "redondos" escolhidos por nós, não informação sobre a solução.
T_SCALE = 5.0    # s
L_SCALE = 50.0   # m

# Malha de tempo para previsão: vai além do voo real (até 7 s) para vermos o
# que cada modelo diz sobre a descida e o impacto, mesmo onde não há dados.
T_PRED = np.linspace(0, 7.0, 701)


# ---------------------------------------------------------------------------
# Modelo 1: regressão polinomial
# ---------------------------------------------------------------------------
def fit_polynomial(t_obs, x_obs, y_obs, degree=3):
    """Ajusta um polinómio de grau 'degree' a x(t) e outro a y(t) (mínimos quadrados)."""
    px = np.polyfit(t_obs, x_obs, degree)
    py = np.polyfit(t_obs, y_obs, degree)
    return lambda t: (np.polyval(px, t), np.polyval(py, t))


# ---------------------------------------------------------------------------
# Modelo 2: spline de suavização
# ---------------------------------------------------------------------------
def fit_spline(t_obs, x_obs, y_obs, noise_std):
    """
    Spline cúbica de suavização. O parâmetro s controla quanto a curva pode
    afastar-se dos pontos: s = n * sigma^2 é a escolha clássica (a soma dos erros
    ao quadrado deve ser parecida com a que o ruído causaria).
    Fora dos dados, a spline continua o último polinómio cúbico (extrapolação).
    """
    s = len(t_obs) * noise_std**2
    sx = UnivariateSpline(t_obs, x_obs, k=3, s=s)
    sy = UnivariateSpline(t_obs, y_obs, k=3, s=s)
    return lambda t: (sx(t), sy(t))


# ---------------------------------------------------------------------------
# Modelo 3: rede neuronal só-dados  t -> (x, y)
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """Rede pequena totalmente ligada: 1 entrada (t), 'n_out' saídas, ativação tanh."""
    def __init__(self, n_out=2, hidden=32, layers=3):
        super().__init__()
        modules = [nn.Linear(1, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            modules += [nn.Linear(hidden, hidden), nn.Tanh()]
        modules.append(nn.Linear(hidden, n_out))
        self.net = nn.Sequential(*modules)

    def forward(self, t):
        return self.net(t)


def fit_nn(t_obs, x_obs, y_obs, epochs=4000, lr=1e-3):
    """Treina a rede só com a data loss (MSE nos pontos observados)."""
    torch.manual_seed(SEED)
    model = MLP(n_out=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # normalizar entradas e saídas
    t = torch.tensor(t_obs / T_SCALE, dtype=torch.float32).reshape(-1, 1)
    xy = torch.tensor(np.stack([x_obs, y_obs], axis=1) / L_SCALE, dtype=torch.float32)

    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.mean((model(t) - xy) ** 2)   # data loss
        loss.backward()
        opt.step()

    def predict(t_new):
        with torch.no_grad():
            out = model(torch.tensor(t_new / T_SCALE, dtype=torch.float32).reshape(-1, 1))
        out = out.numpy() * L_SCALE
        return out[:, 0], out[:, 1]
    return predict


# ---------------------------------------------------------------------------
# Avaliação (reutilizada no passo 3-5 para a PINN)
# ---------------------------------------------------------------------------
def observed_mask(t, t_obs, gap_frac=None, t_flight=None):
    """
    True nos instantes 'dentro da zona observada' (interpolação):
    entre a primeira e a última observação e fora de um eventual buraco (gap).
    O resto do voo é extrapolação / zona sem dados.
    """
    mask = (t >= t_obs.min()) & (t <= t_obs.max())
    if gap_frac is not None:
        in_gap = (t > gap_frac[0] * t_flight) & (t < gap_frac[1] * t_flight)
        mask &= ~in_gap
    return mask


def impact_metrics(t, x, y):
    """
    A partir de uma trajetória prevista (em T_PRED), calcula o tempo de voo
    (primeira vez que y passa de positivo para <= 0 depois de subir), o alcance
    (x nesse instante) e a altura máxima até ao impacto.
    Se o modelo nunca 'cai' ao chão, devolve NaN (trajetória fisicamente impossível).
    """
    i_top = np.argmax(y)
    after = np.where(y[i_top:] <= 0)[0]
    if len(after) == 0:
        return {"alcance_m": np.nan, "altura_max_m": float(y[i_top]), "tempo_voo_s": np.nan}
    i = i_top + after[0]
    # interpolação linear entre o último ponto acima do chão e o primeiro abaixo
    frac = y[i - 1] / (y[i - 1] - y[i])
    t_imp = t[i - 1] + frac * (t[i] - t[i - 1])
    x_imp = x[i - 1] + frac * (x[i] - x[i - 1])
    return {"alcance_m": float(x_imp), "altura_max_m": float(y[:i].max()), "tempo_voo_s": float(t_imp)}


def evaluate(predict, t_true, z_true, t_obs, gap_frac=None):
    """Calcula todas as métricas de um modelo (uma função t -> (x, y))."""
    t_flight = t_true[-1]
    x_p, y_p = predict(t_true)
    err2 = (x_p - z_true[:, 0]) ** 2 + (y_p - z_true[:, 1]) ** 2   # erro de posição ao quadrado
    mask = observed_mask(t_true, t_obs, gap_frac, t_flight)
    metrics = {
        "rmse_total_m": float(np.sqrt(err2.mean())),
        "rmse_dentro_m": float(np.sqrt(err2[mask].mean())),
        "rmse_fora_m": float(np.sqrt(err2[~mask].mean())) if (~mask).any() else np.nan,
    }
    metrics.update(impact_metrics(T_PRED, *predict(T_PRED)))
    return metrics


def load_true():
    d = np.load(os.path.join(DATA_DIR, "true_trajectory.npz"))
    return d["t"], d["z"]


def load_obs(name):
    d = np.load(os.path.join(DATA_DIR, f"obs_{name}.npz"))
    return d["t"], d["x"], d["y"], float(d["noise_std"])


def fit_all_classical(t_obs, x_obs, y_obs, noise_std):
    """Treina os três baselines e devolve um dicionário nome -> função de previsão."""
    return {
        "Polinomial (grau 3)": fit_polynomial(t_obs, x_obs, y_obs),
        "Spline": fit_spline(t_obs, x_obs, y_obs, noise_std),
        "Rede só-dados": fit_nn(t_obs, x_obs, y_obs),
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_true, z_true = load_true()
    true_m = impact_metrics(t_true, z_true[:, 0], z_true[:, 1])
    true_m["tempo_voo_s"] = float(t_true[-1])
    true_m["alcance_m"] = float(z_true[-1, 0])

    rows = []
    saved = {}
    colors = {"Polinomial (grau 3)": "tab:blue", "Spline": "tab:green", "Rede só-dados": "tab:orange"}

    for name in REGIMES:
        t_obs, x_obs, y_obs, noise_std = load_obs(name)
        gap = REGIMES[name].get("gap")
        models = fit_all_classical(t_obs, x_obs, y_obs, noise_std)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        # gráfico da trajetória no plano (x, y)
        ax = axes[0]
        ax.plot(z_true[:, 0], z_true[:, 1], "k-", lw=2, label="Trajetória verdadeira")
        ax.scatter(x_obs, y_obs, color="tab:red", s=18, zorder=4, label="Observações")
        # gráfico de y ao longo do tempo (mostra bem a extrapolação)
        axes[1].plot(t_true, z_true[:, 1], "k-", lw=2, label="Verdadeira")
        axes[1].scatter(t_obs, y_obs, color="tab:red", s=18, zorder=4, label="Observações")

        for model_name, predict in models.items():
            m = evaluate(predict, t_true, z_true, t_obs, gap)
            rows.append({"regime": name, "modelo": model_name, **m})
            x_p, y_p = predict(T_PRED)
            saved[f"{name}|{model_name}"] = np.stack([x_p, y_p], axis=1)
            ax.plot(x_p, y_p, "--", color=colors[model_name], label=model_name)
            axes[1].plot(T_PRED, y_p, "--", color=colors[model_name], label=model_name)

        ax.set_xlim(-5, 120); ax.set_ylim(-20, 50)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_title(f"Trajetória — regime {name}")
        ax.axhline(0, color="gray", lw=0.8); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1]
        ax.set_xlim(0, 7); ax.set_ylim(-20, 50)
        ax.set_xlabel("t (s)"); ax.set_ylabel("y (m)")
        ax.set_title(f"Altura ao longo do tempo — regime {name}")
        ax.axhline(0, color="gray", lw=0.8); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"step2_{name}.png"), dpi=150)
        plt.close(fig)

    # guardar métricas numa tabela CSV
    keys = ["regime", "modelo", "rmse_total_m", "rmse_dentro_m", "rmse_fora_m",
            "alcance_m", "altura_max_m", "tempo_voo_s"]
    with open(os.path.join(RESULTS_DIR, "step2_metrics.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        f.write(f"verdadeiro,-,0,0,0,{true_m['alcance_m']:.2f},{true_m['altura_max_m']:.2f},{true_m['tempo_voo_s']:.2f}\n")
        for r in rows:
            f.write(",".join([r["regime"], r["modelo"]] + [f"{r[k]:.2f}" for k in keys[2:]]) + "\n")
    np.savez(os.path.join(RESULTS_DIR, "predictions_classical.npz"), t=T_PRED, **saved)

    # imprimir a tabela no terminal
    print(f"Verdadeiro: alcance {true_m['alcance_m']:.2f} m | altura {true_m['altura_max_m']:.2f} m | "
          f"voo {true_m['tempo_voo_s']:.2f} s")
    print(f"{'regime':<13}{'modelo':<21}{'RMSE dentro':>12}{'RMSE fora':>11}{'alcance':>9}{'altura':>8}{'voo':>7}")
    for r in rows:
        print(f"{r['regime']:<13}{r['modelo']:<21}{r['rmse_dentro_m']:>12.2f}{r['rmse_fora_m']:>11.2f}"
              f"{r['alcance_m']:>9.2f}{r['altura_max_m']:>8.2f}{r['tempo_voo_s']:>7.2f}")


if __name__ == "__main__":
    main()
