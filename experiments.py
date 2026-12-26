import torch
import time

from realnvp import RealNVP
from initialisation import initialise_flow
from train import outer_loop
from entropy import estimate_entropy
from lds import constraint_residual, primary_eigenvalues
from partition import (
    precompute_quadrature,
    precompute_real_quadrature,
    optimise_dual,
    dual_objective,
    log_real_probability
)
from decomposition import decompose_kl, region_probabilities

def run_experiment(seed, target, lam_star, entropy_star, v3):
    torch.manual_seed(seed)
    # Hyperparameters
    batch_size = 500
    evaluation_size = 8192
    inner_iterations = 2500
    outer_iterations = 20
    lr = 1e-3
    gamma = 0.25
    beta = 4.
    c = 1e-3

    lam = torch.zeros(4, dtype=torch.float64)

    # Gaussian initialisation
    print("--- Gaussian initialisation ---")

    model = RealNVP().double()
    initialise_flow(model, sigma=5., iterations=10000, batch_size=batch_size, lr=lr)

    print("Initialisation complete.")

    # Fresh Adam optimiser
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    # EPI training
    print("\n--- Beginning EPI training ---")

    start = time.time()

    histories = outer_loop(
        model,
        optimiser,
        target,
        lam,
        c,
        batch_size,
        inner_iterations,
        outer_iterations,
        evaluation_size,
        gamma,
        beta
    )

    elapsed = time.time() - start

    losses, entropies, residuals, lambdas, penalties, converged = histories

    # Convert histories into tensors
    losses = torch.tensor(losses, dtype=torch.float64)
    entropies = torch.tensor(entropies, dtype=torch.float64)
    residuals = torch.stack(residuals)
    lambdas = torch.stack(lambdas)
    penalties = torch.tensor(penalties, dtype=torch.float64)
    epochs = len(residuals) - 1

    residual_norms = torch.linalg.vector_norm(residuals, dim=1)

    # Independent evaluation
    with torch.no_grad():
        x = torch.randn(100000, 4, dtype=torch.float64)
        z, log_det = model(x)

        final_entropy = estimate_entropy(log_det, z.shape[1])
        final_residual = constraint_residual(z, target)
        final_norm = torch.linalg.vector_norm(final_residual)

        alpha, beta_eig = primary_eigenvalues(z)
        frequency = beta_eig / (2 * torch.pi)

        # Emergent properties
        mean_alpha = alpha.mean()
        std_alpha = alpha.std()
        mean_frequency = frequency.mean()
        std_frequency = frequency.std()

        # Oscillatory proportion
        oscillatory = (beta_eig > 0).double().mean()

        # Mode coverage
        mode_1 = ((z[:, 1] < 0) & (z[:, 2] > 0)).double().mean()
        mode_2 = ((z[:, 1] > 0) & (z[:, 2] < 0)).double().mean()
        mode_imbalance = torch.abs(mode_1 - mode_2)

        w1, w2, w3 = region_probabilities(z)

        (
            entropy_gap,
            correction,
            total_kl,
            real_kl,
            rot_kl,
            within_kl
        ) = decompose_kl(
            z, entropy_star, final_entropy,
            lam_star, final_residual, v3
        )

        results = {
        "seed": seed,
        "converged": converged,
        "epochs": epochs,
        "training_time": elapsed,
        "entropy": final_entropy.item(),
        "residual_norm": final_norm.item(),
        "mean_alpha": mean_alpha.item(),
        "std_alpha": std_alpha.item(),
        "mean_frequency": mean_frequency.item(),
        "std_frequency": std_frequency.item(),
        "oscillatory": oscillatory.item(),
        "mode_1": mode_1.item(),
        "mode_2": mode_2.item(),
        "mode_imbalance": mode_imbalance.item(),
        "final_c": penalties[-1].item(),
        "w1": w1.item(),
        "w2": w2.item(),
        "w3": w3.item(),
        "entropy_gap": entropy_gap.item(),
        "constraint_correction": correction.item(),
        "total_kl": total_kl.item(),
        "real_kl": real_kl.item(),
        "rotation_kl": rot_kl.item(),
        "within_kl": within_kl.item(),
        "real_pct": (100 * real_kl / total_kl).item(),
        "rotation_pct": (100 * rot_kl / total_kl).item(),
        "within_pct": (100 * within_kl / total_kl).item(),
    }

    return results

def compute_benchmark(target, n=400):
    log_A_osc, T_osc = precompute_quadrature(n)
    log_A_real, T_real = precompute_real_quadrature(n)
    log_A = torch.cat([log_A_osc, log_A_real])
    T = torch.cat([T_osc, T_real], dim=0)
    lam_star = optimise_dual(log_A, T, target)
    entropy_star = dual_objective(lam_star, log_A, T, target)
    log_v3 = log_real_probability(lam_star, n)
    v3 = torch.exp(log_v3)
    return lam_star, entropy_star, v3

if __name__ == "__main__":
    import pandas as pd

    target = torch.tensor([
        0.,
        2 * torch.pi,
        0.25 ** 2,
        (torch.pi / 5) ** 2
    ], dtype=torch.float64)

    lam_star, entropy_star, v3 = compute_benchmark(target)

    all_results = []

    for seed in range(10):
        print(f"\n{'=' * 50}")
        print(f"Running experiment {seed + 1}/10 | Seed: {seed}")
        print(f"{'=' * 50}")

        results = run_experiment(
            seed, target, lam_star, entropy_star, v3
        )
        all_results.append(results)

        print("\n--- Experiment results ---")
        for key, value in results.items():
            print(f"{key}: {value}")

        # Save progress after each experiment
        df = pd.DataFrame(all_results)
        df.to_csv("epi_decomposition.csv", index=False)

    print("\n--- Multi-seed reproducibility ---")
    print(df.to_string(index=False))

    print("\n--- Summary statistics ---")
    print(df.describe().T)

    print("\n--- Convergence rate ---")
    print(f"{100 * df['converged'].mean():.1f}%")

    converged_df = df[df["converged"]]

    if not converged_df.empty:
        print("\n--- Converged runs only ---")
        print(converged_df.describe().T)

    print("\nResults saved to epi_decomposition.csv")