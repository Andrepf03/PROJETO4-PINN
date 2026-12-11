import os
import numpy as np
import matplotlib.pyplot as plt

from simulate_projectile import REGIMES, RESULTS_DIR, K_TRUE
from classical_models import fit_nn, evaluate, load_true, load_obs, T_PRED
from pinn_projectile import train_pinn, make_predict

K_INIT = 0.05   # palpite inicial para k (5x o valor verdadeiro) -> a PINN tem de "descobrir" o resto
WARMUP = 1000   # épocas iniciais só com dados (ver train_pinn)


def k_from_polynomial(t_obs, x_obs, y_obs, degree=3):
    """
    Estimativa só-dados de k: ajusta polinómios a x(t) e y(t), deriva-os
    (velocidade = 1.ª derivada, aceleração = 2.ª derivada) e usa a equação
    dvx/dt = -k |v| vx  =>  k = -ax / (|v| vx).
    Como k(t) sai diferente em cada instante, usamos a mediana na janela observada.
    """
    px = np.polyfit(t_obs, x_obs, degree)
    py = np.polyfit(t_obs, y_obs, degree)
    t = np.linspace(t_obs.min(), t_obs.max(), 200)
    vx = np.polyval(np.polyder(px, 1), t)
    vy = np.polyval(np.polyder(py, 1), t)
    ax = np.polyval(np.polyder(px, 2), t)
    k_t = -ax / (np.sqrt(vx**2 + vy**2) * vx)
    return float(np.median(k_t))


def main():
    t_true, z_true = load_true()
    rows = []
    k_histories = {}

    for name in REGIMES:
        print(f"Regime {name}:")
        t_obs, x_obs, y_obs, _ = load_obs(name)
        gap = REGIMES[name].get("gap")

        # PINN com k desconhecido (treinável), a começar em K_INIT
        model, hist = train_pinn(t_obs, x_obs, y_obs, lambda_phys=1.0, k_init=K_INIT,
                                 warmup=WARMUP, verbose=True)
        k_pinn = model.k().item()
        k_histories[name] = hist["k"]
        k_poly = k_from_polynomial(t_obs, x_obs, y_obs)

        pinn = make_predict(model)
        nn_only = fit_nn(t_obs, x_obs, y_obs)
        m_pinn = evaluate(pinn, t_true, z_true, t_obs, gap)
        m_nn = evaluate(nn_only, t_true, z_true, t_obs, gap)
        rows.append({"regime": name, "k_pinn": k_pinn, "k_poly": k_poly, **m_pinn,
                     "nn_rmse_fora_m": m_nn["rmse_fora_m"], "nn_alcance_m": m_nn["alcance_m"]})

        # gráfico: trajetória com k estimado
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, xlabel in zip(axes, ["x (m)", "t (s)"]):
            ax.plot(z_true[:, 0] if xlabel == "x (m)" else t_true, z_true[:, 1], "k-", lw=2,
                    label=f"Verdadeira (k = {K_TRUE})")
            ax.scatter(x_obs if xlabel == "x (m)" else t_obs, y_obs, color="tab:red", s=18,
                       zorder=4, label="Observações")
            for lbl, predict, color in [("Rede só-dados", nn_only, "tab:orange"),
                                        (f"PINN (k estimado = {k_pinn:.4f})", pinn, "tab:purple")]:
                x_p, y_p = predict(T_PRED)
                ax.plot(x_p if xlabel == "x (m)" else T_PRED, y_p, "--", color=color, lw=2, label=lbl)
            ax.set_xlabel(xlabel); ax.set_ylabel("y (m)")
            ax.set_xlim((-5, 120) if xlabel == "x (m)" else (0, 7)); ax.set_ylim(-20, 50)
            ax.axhline(0, color="gray", lw=0.8); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        axes[0].set_title(f"Trajetória com k desconhecido — regime {name}")
        axes[1].set_title(f"Altura ao longo do tempo — regime {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"step4_{name}.png"), dpi=150)
        plt.close(fig)

    # gráfico: como a estimativa de k evolui durante o treino
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, ks in k_histories.items():
        ax.plot(ks, label=f"PINN — {name}")
    ax.axhline(K_TRUE, color="k", ls="--", label=f"k verdadeiro = {K_TRUE}")
    ax.set_xlabel("Época"); ax.set_ylabel("k = c/m (1/m)")
    ax.set_title("Estimativa do coeficiente de arrasto durante o treino")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "step4_k_evolution.png"), dpi=150)
    plt.close(fig)

    # tabela de resultados
    keys = ["k_pinn", "k_poly", "rmse_dentro_m", "rmse_fora_m", "alcance_m", "altura_max_m",
            "tempo_voo_s", "nn_rmse_fora_m", "nn_alcance_m"]
    with open(os.path.join(RESULTS_DIR, "step4_metrics.csv"), "w") as f:
        f.write("regime,k_verdadeiro,erro_k_pinn_pct,erro_k_poly_pct," + ",".join(keys) + "\n")
        for r in rows:
            e_pinn = 100 * (r["k_pinn"] - K_TRUE) / K_TRUE
            e_poly = 100 * (r["k_poly"] - K_TRUE) / K_TRUE
            f.write(f"{r['regime']},{K_TRUE},{e_pinn:.1f},{e_poly:.1f}," +
                    ",".join(f"{r[k]:.4f}" if k.startswith("k_") else f"{r[k]:.2f}" for k in keys) + "\n")

    print(f"\nk verdadeiro = {K_TRUE}  (palpite inicial da PINN = {K_INIT})")
    print(f"{'regime':<13}{'k PINN':>9}{'erro':>8}{'k polin.':>10}{'erro':>9}"
          f"{'RMSE fora':>11}{'alcance':>9}{'voo':>7}")
    for r in rows:
        e_pinn = 100 * (r["k_pinn"] - K_TRUE) / K_TRUE
        e_poly = 100 * (r["k_poly"] - K_TRUE) / K_TRUE
        print(f"{r['regime']:<13}{r['k_pinn']:>9.4f}{e_pinn:>7.1f}%{r['k_poly']:>10.4f}{e_poly:>8.1f}%"
              f"{r['rmse_fora_m']:>11.2f}{r['alcance_m']:>9.2f}{r['tempo_voo_s']:>7.2f}")


if __name__ == "__main__":
    main()
