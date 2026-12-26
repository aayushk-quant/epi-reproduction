import torch
import numpy as np
from numpy.polynomial.legendre import leggauss
import math

def quadrature_grid(n=200):
    nodes_arr, weights_arr = leggauss(n)
    nodes = torch.tensor(nodes_arr, dtype=torch.float64)
    weights = torch.tensor(weights_arr, dtype=torch.float64)
    nodes_u = nodes * 10
    nodes_b = nodes * 5 + 5
    U, B = torch.meshgrid(nodes_u, nodes_b, indexing="ij")
    W = torch.outer(weights, weights)
    return U, B, W

def geometric_weight(U, B):
    D = torch.minimum(10 - torch.abs(U), torch.sqrt(100 - B ** 2))
    G = 16 * B * (D * (math.log(100) - torch.log(B ** 2 + D ** 2)) + 2 * D - 2 * B * torch.atan(D / B))
    return G

def sufficient_statistics(U, B):
    T = torch.stack([U, B, U ** 2, (B - 2 * torch.pi) ** 2], dim = -1)
    return T

def precompute_quadrature(n=200):
    U, B, W = quadrature_grid(n)
    G = geometric_weight(U, B)
    T = sufficient_statistics(U, B)
    A = 50 * W * G
    log_A = torch.log(A)
    return log_A.flatten(), T.reshape(-1, 4)

def log_partition(lam, log_A, T):
    log_Z_osc = torch.logsumexp(log_A + T @ lam, dim = 0)
    return log_Z_osc

def dual_objective(lam, log_A, T, target):
    f_lam = log_partition(lam, log_A, T) - lam @ target
    return f_lam

def gradient_hessian(lam, log_A, T, target):
    p = torch.softmax(log_A + T @ lam, dim=0)
    mean_T = T.T @ p
    gradient = mean_T - target
    hessian = T.T @ (p.unsqueeze(1) * T) - torch.outer(mean_T, mean_T)
    return gradient, hessian

def newton_step(lam, log_A, T, target):
    gradient, hessian = gradient_hessian(lam, log_A, T, target)
    d = torch.linalg.solve(hessian, gradient)
    eta = 1.
    a = 1e-4
    do = dual_objective(lam, log_A, T, target)
    while dual_objective(lam - eta * d, log_A, T, target) > do - a * eta * gradient @ d:
        eta = eta / 2
    lam = lam - eta * d
    return lam

def optimise_dual(log_A, T, target, tol=1e-10, max_iter=100):
    lam = torch.zeros(4, dtype = torch.float64)
    for _ in range(max_iter):
        gradient, _ = gradient_hessian(lam, log_A, T, target)
        if torch.linalg.vector_norm(gradient) < tol:
            break
        lam = newton_step(lam, log_A, T, target)
    return lam

def real_partition_upper_bound(lam):
    exponent = (
        4 * torch.pi**2 * lam[3]
        - lam[0]**2 / (4 * lam[2])
    )
    return 20**4 * torch.exp(exponent)

def real_quadrature_grid(n=200):
    nodes_arr, weights_arr = leggauss(n)
    nodes = torch.tensor(nodes_arr, dtype=torch.float64)
    weights = torch.tensor(weights_arr, dtype=torch.float64)
    nodes_u = nodes * 10
    nodes_r = nodes * 5 * np.sqrt(2) + 5 * np.sqrt(2)
    U, R = torch.meshgrid(nodes_u, nodes_r, indexing="ij")
    W = torch.outer(weights, weights)
    return U, R, W

def xlogabsx(x):
    xlogabsx = torch.xlogy(x, torch.abs(x))
    return xlogabsx

def real_antiderivative(R, V):
    Q = R - V
    P = R + V
    r_a = V * math.log(100) + xlogabsx(Q) -  xlogabsx(P) + 2 * V
    return r_a

def real_geometric_weight(U, R):
    L = torch.sqrt(torch.clamp(R ** 2 - 100, min=0))
    U_bound = 10 - torch.abs(U)
    G_real = torch.where(L <= U_bound, 16 * R * (real_antiderivative(R, U_bound) - real_antiderivative(R, L)), 0)
    return G_real

def real_sufficient_statistics(U, R):
    a = U + R
    beta = torch.zeros_like(U)
    a_squared = a ** 2
    beta_deviation = torch.full_like(U, 4 * torch.pi ** 2)
    T = torch.stack([a, beta, a_squared, beta_deviation], dim = -1)
    return T

def precompute_real_quadrature(n=200):
    U, R, W = real_quadrature_grid(n)
    G = real_geometric_weight(U, R)
    T = real_sufficient_statistics(U, R)
    A = 50 * np.sqrt(2) * W * G
    mask = A > 0
    log_A = torch.log(A[mask])
    return log_A, T[mask]

def log_real_probability(lam, n=200):
    log_A, T = precompute_quadrature(n)
    log_A_real, T_real = precompute_real_quadrature(n)
    lp = log_partition(lam, log_A, T)
    lp_real = log_partition(lam, log_A_real, T_real)
    combined_lp = torch.logaddexp(lp, lp_real)
    log_v3 = lp_real - combined_lp
    return log_v3


if __name__ == "__main__":
    log_A, T = precompute_quadrature(n=200)
    lam = torch.zeros(4, dtype=torch.float64, requires_grad=True)

    print("--- Shape validation ---")
    print("log_A shape:", log_A.shape)
    print("T shape:", T.shape)

    print("\n--- Numerical validation ---")
    print("Finite log_A:", torch.isfinite(log_A).all().item())
    print("Finite T:", torch.isfinite(T).all().item())

    log_Z = log_partition(lam, log_A, T)
    Z = torch.exp(log_Z)

    print("\n--- Partition function validation ---")
    print("Log partition:", log_Z.item())
    print("Partition:", Z.item())
    print("Volume bound:", 0 < Z.item() < 80000)
    print("Oscillatory proportion:", Z.item() / 20**4)

    log_Z.backward()

    print("\n--- Gradient validation ---")
    print("Gradient:", lam.grad)
    print("Finite gradient:", torch.isfinite(lam.grad).all().item())

    print("\n--- Quadrature convergence ---")
    for n in [50, 100, 200, 400, 800]:
        log_A, T = precompute_quadrature(n)
        log_Z = log_partition(lam, log_A, T)
        print(f"n={n}: Z = {torch.exp(log_Z).item():.10f}")

    print("\n--- Gradient and Hessian validation ---")

    log_A, T = precompute_quadrature(n=200)

    target = torch.tensor([
        0.,
        2 * torch.pi,
        0.25 ** 2,
        (torch.pi / 5) ** 2
    ], dtype=torch.float64)

    lam = torch.tensor(
        [0.1, 0.2, -0.5, -0.3],
        dtype=torch.float64,
        requires_grad=True
    )

    gradient, hessian = gradient_hessian(lam, log_A, T, target)

    # Independent autograd verification
    def objective(l):
        return dual_objective(l, log_A, T, target)

    grad_auto = torch.autograd.functional.jacobian(objective, lam)
    hess_auto = torch.autograd.functional.hessian(objective, lam)

    print("Gradient shape:", gradient.shape)
    print("Hessian shape:", hessian.shape)

    print("Gradient agreement:",
          torch.allclose(gradient, grad_auto, atol=1e-10))

    print("Hessian agreement:",
          torch.allclose(hessian, hess_auto, atol=1e-10))

    print("Maximum gradient error:",
          (gradient - grad_auto).abs().max().item())

    print("Maximum Hessian error:",
          (hessian - hess_auto).abs().max().item())

    print("Symmetric:",
          torch.allclose(hessian, hessian.T, atol=1e-10))

    eigenvalues = torch.linalg.eigvalsh(hessian)

    print("Eigenvalues:", eigenvalues.detach())
    print("Positive definite:", (eigenvalues > 0).all().item())


    print("\n--- Maximum entropy benchmark ---")

    log_A, T = precompute_quadrature(n=200)
    lam_star = optimise_dual(log_A, T, target)

    gradient, hessian = gradient_hessian(
        lam_star, log_A, T, target
    )

    entropy_star = dual_objective(
        lam_star, log_A, T, target
    )

    print("Optimal multipliers:", lam_star)
    print("Gradient:", gradient)
    print("Residual norm:", torch.linalg.vector_norm(gradient).item())
    print("Target moments:", target)
    print("Achieved moments:", gradient + target)
    print("Maximum entropy:", entropy_star.item())
    print("Hessian eigenvalues:", torch.linalg.eigvalsh(hessian))

    print("\n--- Optimal quadrature convergence ---")

    for n in [50, 100, 200, 400, 800]:
        log_A, T = precompute_quadrature(n)
        if T[:, 2].min().item() > target[2].item():
            print(f"n={n}: Infeasible quadrature grid")
            continue
        lam_star = optimise_dual(log_A, T, target)

        entropy_star = dual_objective(
            lam_star, log_A, T, target
        )

        gradient, _ = gradient_hessian(
            lam_star, log_A, T, target
        )

        print(f"\nn = {n}")
        print("Multipliers:", lam_star)
        print(f"Entropy: {entropy_star.item():.12f}")
        print(f"Residual norm: {torch.linalg.vector_norm(gradient).item():.3e}")

    print("\n--- Real eigenvalue contribution ---")

    Z_real_upper = real_partition_upper_bound(lam_star)
    Z_osc = torch.exp(log_partition(lam_star, log_A, T))

    relative_bound = Z_real_upper / Z_osc
    entropy_gap_bound = torch.log1p(relative_bound)

    print("Oscillatory partition:", Z_osc.item())
    print("Real partition upper bound:", Z_real_upper.item())
    print("Relative contribution bound:", relative_bound.item())
    print("Entropy gap bound:", entropy_gap_bound.item())

    print("\n--- Real partition validation ---")

    lam_zero = torch.zeros(4, dtype=torch.float64)

    for n in [50, 100, 200, 400, 800]:
        log_A_real, T_real = precompute_real_quadrature(n)
        log_A_osc, T_osc = precompute_quadrature(n)

        Z_real = torch.exp(
            log_partition(lam_zero, log_A_real, T_real)
        )
        Z_osc = torch.exp(
            log_partition(lam_zero, log_A_osc, T_osc)
        )

        total = Z_real + Z_osc
        relative_error = torch.abs(total - 20**4) / 20**4

        print(f"\nn = {n}")
        print(f"Real partition: {Z_real.item():.10f}")
        print(f"Oscillatory partition: {Z_osc.item():.10f}")
        print(f"Total volume: {total.item():.10f}")
        print(f"Relative error: {relative_error.item():.3e}")
        print("Finite log weights:",
              torch.isfinite(log_A_real).all().item())

    print("\n--- Real eigenvalue probability convergence ---")

    log_A, T = precompute_quadrature(200)
    lam_star = optimise_dual(log_A, T, target)

    for n in [100, 200, 400, 800]:
        log_v3 = log_real_probability(lam_star, n)
        v3 = torch.exp(log_v3)

        print(f"\nn = {n}")
        print(f"Log probability: {log_v3.item():.12f}")
        print(f"Probability: {v3.item():.12e}")
        print("Below previous upper bound:",
              v3.item() <= 2.4262100499335444e-19)
        print("Finite:", torch.isfinite(log_v3).item())