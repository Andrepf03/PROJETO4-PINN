import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from simulate_projectile import REGIMES, RESULTS_DIR, DATA_DIR, G, K_TRUE, NOISE_LEVELS
from classical_models import (fit_all_classical, evaluate, load_true, load_obs, T_PRED)
from pinn_projectile import train_pinn, make_predict, derivative
from inverse_problem import K_INIT, WARMUP

LAMBDAS = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0]
COLORS = {"Polinomial (grau 3)": "tab:blue", "Spline": "tab:green",
          "Rede só-dados": "tab:orange", "PINN": "tab:purple"}


def train_inverse_pinn(t_obs, x_obs, y_obs, lambda_phys=1.0):
    """PINN com k desconhecido, com as mesmas definições do passo 4."""
    model, hist = train_pinn(t_obs, x_obs, y_obs, lambda_phys=lambda_phys,
                             k_init=K_INIT, warmup=WARMUP)
    return model


def write_csv(path, rows, keys):
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(r[k] if isinstance(r[k], str) else f"{r[k]:.4f}" for k in keys) + "\n")


# ---------------------------------------------------------------------------
# A) Comparação final de todos os modelos em todos os regimes
# ---------------------------------------------------------------------------
def experiment_final(t_true, z_true):
    print("A) Comparação final de todos os modelos")
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, name in zip(axes.ravel(), REGIMES):
        t_obs, x_obs, y_obs, noise_std = load_obs(name)
        gap = REGIMES[name].get("gap")
        models = fit_all_classical(t_obs, x_obs, y_obs, noise_std)
        pinn_model = train_inverse_pinn(t_obs, x_obs, y_obs)
        models["PINN"] = make_predict(pinn_model)

        ax.plot(z_true[:, 0], z_true[:, 1], "k-", lw=2.5, label="Verdadeira")
        ax.scatter(x_obs, y_obs, color="tab:red", s=18, zorder=5, label="Observações")
        for model_name, predict in models.items():
            m = evaluate(predict, t_true, z_true, t_obs, gap)
            k_est = pinn_model.k().item() if model_name == "PINN" else np.nan
            rows.append({"regime": name, "modelo": model_name, "k_estimado": k_est, **m})
            x_p, y_p = predict(T_PRED)
            lbl = f"PINN (k = {k_est:.4f})" if model_name == "PINN" else model_name
            ax.plot(x_p, y_p, "--", color=COLORS[model_name], lw=1.8, label=lbl)
        ax.set_xlim(-5, 120); ax.set_ylim(-20, 50)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_title(f"Regime {name}")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
        print(f"   {name} feito")
    fig.suptitle("Comparação final: verdadeira, observações, modelos só-dados e PINN (k desconhecido)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "step5_final_comparison.png"), dpi=150)
    plt.close(fig)

    keys = ["regime", "modelo", "k_estimado", "rmse_total_m", "rmse_dentro_m", "rmse_fora_m",
            "alcance_m", "altura_max_m", "tempo_voo_s"]
    write_csv(os.path.join(RESULTS_DIR, "step5_final_metrics.csv"), rows, keys)
    print(f"   {'regime':<13}{'modelo':<21}{'dentro':>8}{'fora':>8}{'alcance':>9}{'altura':>8}{'voo':>7}")
    for r in rows:
        print(f"   {r['regime']:<13}{r['modelo']:<21}{r['rmse_dentro_m']:>8.2f}{r['rmse_fora_m']:>8.2f}"
              f"{r['alcance_m']:>9.2f}{r['altura_max_m']:>8.2f}{r['tempo_voo_s']:>7.2f}")


# ---------------------------------------------------------------------------
# B) Ablação do peso da physics loss
# ---------------------------------------------------------------------------
def experiment_lambda(t_true, z_true):
    print("B) Ablação do peso da physics loss (lambda)")
    rows = []
    for name in ["sparse_noisy", "early_window"]:
        t_obs, x_obs, y_obs, _ = load_obs(name)
        gap = REGIMES[name].get("gap")
        for lam in LAMBDAS:
            model = train_inverse_pinn(t_obs, x_obs, y_obs, lambda_phys=lam)
            m = evaluate(make_predict(model), t_true, z_true, t_obs, gap)
            rows.append({"regime": name, "lambda": lam, "k_estimado": model.k().item(), **m})
            print(f"   {name:<13} lambda={lam:<6} k={model.k().item():.4f} "
                  f"RMSE dentro={m['rmse_dentro_m']:.2f} fora={m['rmse_fora_m']:.2f} "
                  f"total={m['rmse_total_m']:.2f} alcance={m['alcance_m']:.2f}")

    keys = ["regime", "lambda", "k_estimado", "rmse_total_m", "rmse_dentro_m", "rmse_fora_m",
            "alcance_m", "altura_max_m", "tempo_voo_s"]
    write_csv(os.path.join(RESULTS_DIR, "step5_lambda_ablation.csv"), rows, keys)

    # gráfico: RMSE e k estimado em função de lambda
    # (lambda = 0 é desenhado à esquerda do eixo log, numa posição "falsa" de 1e-3)
    x_pos = [1e-3 if lam == 0 else lam for lam in LAMBDAS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, marker in [("sparse_noisy", "o"), ("early_window", "s")]:
        rr = [r for r in rows if r["regime"] == name]
        axes[0].plot(x_pos, [r["rmse_dentro_m"] for r in rr], marker + "-", label=f"{name} — dentro")
        if name == "early_window":
            axes[0].plot(x_pos, [r["rmse_fora_m"] for r in rr], marker + "--", label=f"{name} — fora")
        axes[1].plot(x_pos, [r["k_estimado"] for r in rr], marker + "-", label=name)
    axes[1].axhline(K_TRUE, color="k", ls="--", label=f"k verdadeiro = {K_TRUE}")
    axes[1].axhline(K_INIT, color="gray", ls=":", label=f"palpite inicial = {K_INIT}")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["0"] + [str(l) for l in LAMBDAS[1:]])
        ax.set_xlabel("Peso da physics loss λ")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("RMSE da trajetória (m)")
    axes[0].set_title("Erro da trajetória vs peso da física")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("k estimado (1/m)")
    axes[1].set_title("Coeficiente de arrasto estimado vs peso da física")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "step5_lambda_ablation.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# C) Robustez ao ruído
# ---------------------------------------------------------------------------
def experiment_noise(t_true, z_true):
    print("C) Robustez ao ruído")
    rows = []
    for s in NOISE_LEVELS:
        d = np.load(os.path.join(DATA_DIR, f"obs_noise_{s}.npz"))
        t_obs, x_obs, y_obs = d["t"], d["x"], d["y"]
        # a spline precisa de sigma > 0 para suavizar; com sigma = 0 interpola os pontos
        models = fit_all_classical(t_obs, x_obs, y_obs, s)
        pinn_model = train_inverse_pinn(t_obs, x_obs, y_obs)
        models["PINN"] = make_predict(pinn_model)
        for model_name, predict in models.items():
            m = evaluate(predict, t_true, z_true, t_obs)
            k_est = pinn_model.k().item() if model_name == "PINN" else np.nan
            rows.append({"ruido_m": s, "modelo": model_name, "k_estimado": k_est, **m})
        print(f"   ruído {s} m feito (k PINN = {pinn_model.k().item():.4f})")

    keys = ["ruido_m", "modelo", "k_estimado", "rmse_total_m", "alcance_m", "altura_max_m", "tempo_voo_s"]
    write_csv(os.path.join(RESULTS_DIR, "step5_noise.csv"),
              [{**r, "ruido_m": f"{r['ruido_m']}"} for r in rows], keys)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for model_name in COLORS:
        rr = [r for r in rows if r["modelo"] == model_name]
        axes[0].plot(NOISE_LEVELS, [r["rmse_total_m"] for r in rr], "o-",
                     color=COLORS[model_name], label=model_name)
        axes[1].plot(NOISE_LEVELS, [abs(r["alcance_m"] - z_true[-1, 0]) for r in rr], "o-",
                     color=COLORS[model_name], label=model_name)
    axes[0].set_ylabel("RMSE da trajetória (m)")
    axes[0].set_title("Erro da trajetória vs ruído das observações")
    axes[1].set_ylabel("|erro do alcance| (m)")
    axes[1].set_title("Erro do ponto de impacto vs ruído")
    for ax in axes:
        ax.set_xlabel("Desvio-padrão do ruído σ (m)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "step5_noise.png"), dpi=150)
    plt.close(fig)

    print(f"   {'ruído':<7}{'modelo':<21}{'RMSE':>7}{'alcance':>9}{'k':>9}")
    for r in rows:
        print(f"   {r['ruido_m']:<7}{r['modelo']:<21}{r['rmse_total_m']:>7.2f}{r['alcance_m']:>9.2f}"
              f"{r['k_estimado']:>9.4f}")


# ---------------------------------------------------------------------------
# D) Consistência física: resíduos da EDO
# ---------------------------------------------------------------------------
def acceleration_residuals(model, t_np):
    """
    Mede se a trajetória (x(t), y(t)) de um modelo respeita as leis do movimento.
    Deriva as POSIÇÕES previstas com autograd: v = dx/dt, a = d2x/dt2, e calcula
       r_ax = ax + k |v| vx          (deve ser 0)
       r_ay = ay + g + k |v| vy      (deve ser 0)
    com o k VERDADEIRO. Usamos o mesmo cálculo para os dois modelos, para ser justo
    (na PINN não usamos as saídas vx, vy, só as posições).
    """
    t = torch.tensor(t_np, dtype=torch.float32).reshape(-1, 1).requires_grad_(True)
    x, y, _, _ = model(t)
    vx, vy = derivative(x, t), derivative(y, t)
    ax, ay = derivative(vx, t), derivative(vy, t)
    speed = torch.sqrt(vx**2 + vy**2)
    r_ax = ax + K_TRUE * speed * vx
    r_ay = ay + G + K_TRUE * speed * vy
    to_np = lambda a: a.detach().numpy().ravel()
    return to_np(r_ax), to_np(r_ay), to_np(ay)


def experiment_residuals(t_true, z_true):
    print("D) Resíduos da EDO (consistência física)")
    rows = []
    regimes = ["sparse_noisy", "early_window"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    t_plot = np.linspace(0, t_true[-1], 300)   # avaliamos ao longo do voo verdadeiro
    for col, name in enumerate(regimes):
        t_obs, x_obs, y_obs, _ = load_obs(name)
        # rede só-dados = a mesma rede com lambda = 0 (para podermos derivar com autograd)
        nn_model, _ = train_pinn(t_obs, x_obs, y_obs, lambda_phys=0.0)
        pinn_model = train_inverse_pinn(t_obs, x_obs, y_obs)

        for model_name, model, color in [("Rede só-dados", nn_model, "tab:orange"),
                                         ("PINN", pinn_model, "tab:purple")]:
            r_ax, r_ay, ay = acceleration_residuals(model, t_plot)
            rms = float(np.sqrt(np.mean(r_ax**2 + r_ay**2)))
            rows.append({"regime": name, "modelo": model_name, "residuo_rms_m_s2": rms,
                         "residuo_max_m_s2": float(np.max(np.sqrt(r_ax**2 + r_ay**2)))})
            axes[0, col].plot(t_plot, np.sqrt(r_ax**2 + r_ay**2), color=color,
                              label=f"{model_name} (RMS = {rms:.2f} m/s²)")
            axes[1, col].plot(t_plot, ay, color=color, label=model_name)

        # aceleração vertical verdadeira (da simulação)
        speed = np.sqrt(z_true[:, 2]**2 + z_true[:, 3]**2)
        ay_true = -G - K_TRUE * speed * z_true[:, 3]
        axes[1, col].plot(t_true, ay_true, "k-", lw=2, label="Verdadeira")
        axes[1, col].axhline(-G, color="gray", ls=":", label="-g (sem arrasto)")

        for row in range(2):
            axes[row, col].axvspan(t_obs.min(), t_obs.max(), color="tab:red", alpha=0.08,
                                   label="Zona observada" if row == 0 else None)
            axes[row, col].set_xlabel("t (s)")
            axes[row, col].grid(alpha=0.3)
            axes[row, col].legend(fontsize=8)
        axes[0, col].set_yscale("log")
        axes[0, col].set_ylabel("|resíduo da EDO| (m/s²)")
        axes[0, col].set_title(f"Resíduo das equações do movimento — {name}")
        axes[1, col].set_ylabel("Aceleração vertical d²y/dt² (m/s²)")
        axes[1, col].set_title(f"Aceleração vertical prevista — {name}")
        axes[1, col].set_ylim(-25, 10)
        print(f"   {name} feito")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "step5_residuals.png"), dpi=150)
    plt.close(fig)

    write_csv(os.path.join(RESULTS_DIR, "step5_residuals.csv"), rows,
              ["regime", "modelo", "residuo_rms_m_s2", "residuo_max_m_s2"])
    for r in rows:
        print(f"   {r['regime']:<13}{r['modelo']:<15} resíduo RMS = {r['residuo_rms_m_s2']:.3f} m/s²"
              f"  máx = {r['residuo_max_m_s2']:.3f} m/s²")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_true, z_true = load_true()
    experiment_final(t_true, z_true)
    experiment_lambda(t_true, z_true)
    experiment_noise(t_true, z_true)
    experiment_residuals(t_true, z_true)


if __name__ == "__main__":
    main()
