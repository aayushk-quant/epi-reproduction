import torch
import math

from partition import (
    precompute_quadrature,
    optimise_dual,
    dual_objective,
    log_real_probability
)
from entropy import estimate_entropy
from lds import constraint_residual, primary_eigenvalues

def bernoulli_kl(w, v):
    x = w / v
    y = (1 - w) / (1 - v)
    kl = torch.xlogy(w, x) + torch.xlogy(1 - w, y)
    return kl

def rotation_imbalance(w1, w2, w3):
    rho = w1 / (w1 + w2)
    rot_kl = (1 - w3) * bernoulli_kl(rho, 0.5)
    return rot_kl

def region_probabilities(z):
    _, b = primary_eigenvalues(z)
    S1 = (b > 0) & (z[:, 1] > 0) & (z[:, 2] < 0)
    S2 = (b > 0) & (z[:, 1] < 0) & (z[:, 2] > 0)
    S3 = ~(S1 | S2)
    w1 = S1.double().mean()
    w2 = S2.double().mean()
    w3 = S3.double().mean()
    return w1, w2, w3

def corrected_kl(entropy_star, entropy, lam_star, residual):
    entropy_gap = entropy_star - entropy
    constraint_correction = lam_star @ residual
    kl = entropy_gap - constraint_correction
    return entropy_gap, constraint_correction, kl

def decompose_kl(z, entropy_star, entropy, lam_star, residual, v3):
    entropy_gap, constraint_correction, total_kl = corrected_kl(entropy_star, entropy, lam_star, residual)
    w1, w2, w3 = region_probabilities(z)
    real_kl = bernoulli_kl(w3, v3)
    rot_kl = rotation_imbalance(w1, w2, w3)
    within_region_kl = total_kl - real_kl - rot_kl
    return entropy_gap, constraint_correction, total_kl, real_kl, rot_kl, within_region_kl


if __name__ == "__main__":
    from realnvp import RealNVP
    from partition import precompute_real_quadrature

    torch.manual_seed(42)

    target = torch.tensor([
        0.,
        2 * torch.pi,
        0.25 ** 2,
        (torch.pi / 5) ** 2
    ], dtype=torch.float64)

    # -----------------------------------------
    # Maximum entropy benchmark
    # -----------------------------------------

    n = 400

    log_A_osc, T_osc = precompute_quadrature(n)
    log_A_real, T_real = precompute_real_quadrature(n)

    log_A = torch.cat([log_A_osc, log_A_real])
    T = torch.cat([T_osc, T_real], dim=0)

    lam_star = optimise_dual(log_A, T, target)
    entropy_star = dual_objective(lam_star, log_A, T, target)

    log_v3 = log_real_probability(lam_star, n)
    v3 = torch.exp(log_v3)

    v1 = (1 - v3) / 2
    v2 = (1 - v3) / 2

    print("\n--- Maximum entropy benchmark ---")
    print("Optimal multipliers:", lam_star)
    print("Maximum entropy:", entropy_star.item())
    print("Optimal real probability:", v3.item())

    # -----------------------------------------
    # Load trained flow
    # -----------------------------------------

    model = RealNVP().double()

    model.load_state_dict(
        torch.load("epi_model.pt", weights_only=True)
    )

    model.eval()

    n_samples = 100000

    with torch.no_grad():
        x = torch.randn(n_samples, 4, dtype=torch.float64)
        z, log_det = model(x)

        entropy = estimate_entropy(log_det, z.shape[1])
        residual = constraint_residual(z, target)

    # -----------------------------------------
    # Region probabilities
    # -----------------------------------------

    w1, w2, w3 = region_probabilities(z)

    print("\n--- Region probabilities ---")

    print(f"Clockwise:     {w1.item():.8f}")
    print(f"Anticlockwise: {w2.item():.8f}")
    print(f"Real:          {w3.item():.8f}")
    print(f"Total:         {(w1 + w2 + w3).item():.8f}")

    # -----------------------------------------
    # KL decomposition
    # -----------------------------------------

    (
        entropy_gap,
        correction,
        total_kl,
        real_kl,
        rot_kl,
        within_kl
    ) = decompose_kl(
        z, entropy_star, entropy, lam_star, residual, v3
    )

    between_kl = real_kl + rot_kl

    print("\n--- Entropy analysis ---")

    print(f"Maximum entropy:       {entropy_star.item():.8f}")
    print(f"Learned entropy:       {entropy.item():.8f}")
    print(f"Raw entropy gap:       {entropy_gap.item():.8f}")
    print(f"Constraint correction: {correction.item():.8f}")
    print(f"Corrected KL:          {total_kl.item():.8f}")

    print("\n--- KL decomposition ---")
    print(f"{'Component':<25} {'Nats':>12} {'Percentage':>12}")
    print("-" * 51)

    components = {
        "Real vs oscillatory": real_kl,
        "Rotation imbalance": rot_kl,
        "Within-region": within_kl
    }

    for name, value in components.items():
        percentage = 100 * value / total_kl
        print(
            f"{name:<25} "
            f"{value.item():>12.8f} "
            f"{percentage.item():>11.4f}%"
        )

    print("-" * 51)
    print(f"{'Total':<25} {total_kl.item():>12.8f} "
          f"{100:>11.4f}%")

    # -----------------------------------------
    # Independent categorical KL verification
    # -----------------------------------------

    w = torch.stack([w1, w2, w3])
    v = torch.stack([v1, v2, v3])

    categorical_kl = torch.sum(torch.xlogy(w, w / v))

    print("\n--- Categorical KL verification ---")

    print("Direct categorical KL:", categorical_kl.item())
    print("Decomposed between-region KL:", between_kl.item())

    print("Absolute error:",
          torch.abs(categorical_kl - between_kl).item())

    print("Agreement:",
          torch.allclose(
              categorical_kl, between_kl,
              atol=1e-10, rtol=0
          ))

    # -----------------------------------------
    # Numerical validation
    # -----------------------------------------

    values = torch.stack([
        total_kl, real_kl, rot_kl, within_kl
    ])

    print("\n--- Numerical validation ---")

    print("Probabilities sum to one:",
          torch.allclose(w.sum(), w.new_tensor(1.)))

    print("All finite:",
          torch.isfinite(values).all().item())

    print("All KL components non-negative:",
          (values >= -1e-10).all().item())

    print("Residual norm:",
          torch.linalg.vector_norm(residual).item())