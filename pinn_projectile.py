import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from simulate_projectile import REGIMES, RESULTS_DIR, G, K_TRUE
from classical_models import (MLP, fit_nn, evaluate, load_true, load_obs,
                              T_SCALE, L_SCALE, T_PRED)

SEED = 42
V_SCALE = 20.0        # escala das velocidades (m/s), só para normalizar
T_COLLOC_MAX = 7.0    # a física é imposta em [0, 7] s (cobre a zona de extrapolação)
N_COLLOC = 200        # número de pontos de colocação


class PINN(torch.nn.Module):
    """
    Rede t -> [x, y, vx, vy] (em unidades físicas).
    Por dentro usa uma MLP normal com entradas/saídas normalizadas.
    Se k_init for dado, k passa a ser um parâmetro TREINÁVEL (usado no passo 4).
    """
    def __init__(self, k_init=None):
        super().__init__()
        self.mlp = MLP(n_out=4, hidden=32, layers=3)
        if k_init is None:
            self.log_k = None
        else:
            # guardamos log(k) para garantir que k > 0 durante o treino
            self.log_k = torch.nn.Parameter(torch.tensor(float(np.log(k_init))))

    def k(self):
        return torch.exp(self.log_k) if self.log_k is not None else torch.tensor(K_TRUE)

    def forward(self, t):
        out = self.mlp(t / T_SCALE)
        x, y = out[:, 0:1] * L_SCALE, out[:, 1:2] * L_SCALE
        vx, vy = out[:, 2:3] * V_SCALE, out[:, 3:4] * V_SCALE
        return x, y, vx, vy


def derivative(f, t):
    """
    Derivada df/dt com autograd. O PyTorch guarda as operações feitas para
    calcular f a partir de t, e aplica a regra da cadeia para trás.
    create_graph=True permite depois fazer backpropagation através desta derivada.
    """
    return torch.autograd.grad(f, t, grad_outputs=torch.ones_like(f), create_graph=True)[0]


def physics_residuals(model, t):
    """
    Resíduos da EDO: lado esquerdo - lado direito de cada equação.
    Se a saída da rede for uma solução exata da física, os 4 resíduos são zero.
    Normalizamos para os quatro terem ordem de grandeza parecida.
    """
    x, y, vx, vy = model(t)
    speed = torch.sqrt(vx**2 + vy**2)
    k = model.k()
    r_x = (derivative(x, t) - vx) / V_SCALE                       # dx/dt = vx
    r_y = (derivative(y, t) - vy) / V_SCALE                       # dy/dt = vy
    r_vx = (derivative(vx, t) + k * speed * vx) / G               # dvx/dt = -k|v|vx
    r_vy = (derivative(vy, t) + G + k * speed * vy) / G           # dvy/dt = -g - k|v|vy
    return r_x, r_y, r_vx, r_vy


def train_pinn(t_obs, x_obs, y_obs, lambda_phys=1.0, k_init=None, epochs=6000, lr=1e-3,
               warmup=0, lr_k_factor=10.0, verbose=False):
    """
    Treina a PINN. Devolve (modelo, histórico das perdas).
    lambda_phys: peso da physics loss (0 dá uma rede só-dados; usado na ablação do passo 5).
    k_init:      se for dado, k é DESCONHECIDO e estimado durante o treino (passo 4).
    warmup:      nas primeiras 'warmup' épocas treinamos SÓ com a data loss. Assim a rede
                 aprende primeiro a seguir os dados, e só depois entra a física (e com ela
                 o k, que só aparece na physics loss). Usado no passo 4.
    lr_k_factor: o k tem uma learning rate 'lr_k_factor' vezes maior do que a da rede,
                 porque tem de percorrer um caminho grande (ex.: de 0.05 até 0.01).
    """
    torch.manual_seed(SEED)
    model = PINN(k_init=k_init)
    # grupos de parâmetros: os pesos da rede e, se existir, o log(k)
    groups = [{"params": model.mlp.parameters(), "lr": lr}]
    if model.log_k is not None:
        groups.append({"params": [model.log_k], "lr": lr_k_factor * lr})
    opt = torch.optim.Adam(groups)
    # decaimento da learning rate: começa em lr e desce suavemente até lr/10 no fim.
    # Passos grandes no início (descer depressa), pequenos no fim (afinar sem "saltar").
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1 / epochs))

    t_d = torch.tensor(t_obs, dtype=torch.float32).reshape(-1, 1)
    xy_d = torch.tensor(np.stack([x_obs, y_obs], axis=1), dtype=torch.float32)
    # pontos de colocação: requires_grad=True para podermos derivar em ordem a t
    t_c = torch.linspace(0, T_COLLOC_MAX, N_COLLOC).reshape(-1, 1).requires_grad_(True)

    history = {"data": [], "phys": [], "k": []}
    for epoch in range(epochs):
        opt.zero_grad()
        # data loss (posições normalizadas)
        x_p, y_p, _, _ = model(t_d)
        data_loss = torch.mean(((torch.cat([x_p, y_p], dim=1) - xy_d) / L_SCALE) ** 2)
        # physics loss (média dos resíduos ao quadrado das 4 equações)
        res = physics_residuals(model, t_c)
        phys_loss = sum(torch.mean(r**2) for r in res)

        if epoch < warmup:
            loss = data_loss                              # aquecimento: só dados
        else:
            loss = data_loss + lambda_phys * phys_loss    # dados + física
        loss.backward()
        opt.step()
        sched.step()   # atualiza a learning rate depois de cada época

        history["data"].append(data_loss.item())
        history["phys"].append(phys_loss.item())
        history["k"].append(model.k().item())
        if verbose and (epoch % 1000 == 0 or epoch == epochs - 1):
            print(f"  época {epoch:5d} | data {data_loss.item():.2e} | phys {phys_loss.item():.2e} "
                  f"| k {model.k().item():.4f}")
    return model, history


def make_predict(model):
    """Converte o modelo numa função numpy t -> (x, y), como os baselines."""
    def predict(t_new):
        with torch.no_grad():
            x, y, _, _ = model(torch.tensor(t_new, dtype=torch.float32).reshape(-1, 1))
        return x.numpy().ravel(), y.numpy().ravel()
    return predict


def main():
    t_true, z_true = load_true()
    rows = []

    for name in REGIMES:
        print(f"Regime {name}:")
        t_obs, x_obs, y_obs, _ = load_obs(name)
        gap = REGIMES[name].get("gap")

        model, hist = train_pinn(t_obs, x_obs, y_obs, lambda_phys=1.0, verbose=True)
        pinn = make_predict(model)
        nn_only = fit_nn(t_obs, x_obs, y_obs)   # baseline mais próximo: a mesma ideia sem física

        for model_name, predict in [("Rede só-dados", nn_only), ("PINN", pinn)]:
            m = evaluate(predict, t_true, z_true, t_obs, gap)
            rows.append({"regime": name, "modelo": model_name, **m})

        # gráfico de comparação
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, (xs_true, xlabel) in zip(axes, [(z_true[:, 0], "x (m)"), (t_true, "t (s)")]):
            ax.plot(xs_true, z_true[:, 1], "k-", lw=2, label="Verdadeira")
            ax.scatter(x_obs if xlabel == "x (m)" else t_obs, y_obs, color="tab:red", s=18,
                       zorder=4, label="Observações")
            for model_name, predict, color in [("Rede só-dados", nn_only, "tab:orange"),
                                               ("PINN (k conhecido)", pinn, "tab:purple")]:
                x_p, y_p = predict(T_PRED)
                ax.plot(x_p if xlabel == "x (m)" else T_PRED, y_p, "--", color=color, lw=2,
                        label=model_name)
            ax.set_xlabel(xlabel); ax.set_ylabel("y (m)")
            ax.set_xlim((-5, 120) if xlabel == "x (m)" else (0, 7)); ax.set_ylim(-20, 50)
            ax.axhline(0, color="gray", lw=0.8); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        axes[0].set_title(f"Trajetória — regime {name}")
        axes[1].set_title(f"Altura ao longo do tempo — regime {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"step3_{name}.png"), dpi=150)
        plt.close(fig)

        # curva das perdas para o regime mais difícil
        if name == "early_window":
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.semilogy(hist["data"], label="Data loss")
            ax.semilogy(hist["phys"], label="Physics loss")
            ax.set_xlabel("Época"); ax.set_ylabel("Perda (escala log, sem unidades)")
            ax.set_title("Evolução das perdas da PINN — regime early_window")
            ax.grid(alpha=0.3); ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(RESULTS_DIR, "step3_loss.png"), dpi=150)
            plt.close(fig)

    keys = ["rmse_total_m", "rmse_dentro_m", "rmse_fora_m", "alcance_m", "altura_max_m", "tempo_voo_s"]
    with open(os.path.join(RESULTS_DIR, "step3_metrics.csv"), "w") as f:
        f.write("regime,modelo," + ",".join(keys) + "\n")
        for r in rows:
            f.write(",".join([r["regime"], r["modelo"]] + [f"{r[k]:.2f}" for k in keys]) + "\n")

    print(f"\n{'regime':<13}{'modelo':<15}{'RMSE dentro':>12}{'RMSE fora':>11}{'alcance':>9}{'altura':>8}{'voo':>7}")
    for r in rows:
        print(f"{r['regime']:<13}{r['modelo']:<15}{r['rmse_dentro_m']:>12.2f}{r['rmse_fora_m']:>11.2f}"
              f"{r['alcance_m']:>9.2f}{r['altura_max_m']:>8.2f}{r['tempo_voo_s']:>7.2f}")


if __name__ == "__main__":
    main()
