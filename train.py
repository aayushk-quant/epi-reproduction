import torch
from entropy import estimate_entropy
from lds import constraint_residual
from augmented_lagrangian import batch_residuals, unbiased_augmented_lagrangian
import matplotlib.pyplot as plt

def epi_step(model, optimiser, target, lam, c, batch_size):
    optimiser.zero_grad()
    x = torch.randn(batch_size, 4, dtype = torch.float64)
    z, log_det = model(x)
    entropy = estimate_entropy(log_det, z.shape[1])
    full_batch_resid = constraint_residual(z, target)
    half_r1, half_r2 = batch_residuals(z, target)
    ual = unbiased_augmented_lagrangian(entropy, lam, c, full_batch_resid, half_r1, half_r2)
    ual.backward()
    optimiser.step()
    return_tuple = ual.item(), entropy.item(), full_batch_resid.detach()
    return return_tuple

def inner_loop(model, optimiser, target, lam, c, batch_size, iterations):
    ual_tracker = []
    entropy_tracker = []
    resid_tracker = []
    for _ in range(iterations):
        ual, entropy, full_batch_resid = epi_step(model, optimiser, target, lam, c, batch_size)
        ual_tracker.append(ual)
        entropy_tracker.append(entropy)
        resid_tracker.append(full_batch_resid)
    return ual_tracker, entropy_tracker, resid_tracker

def update_multipliers(lam, c, residual):
    lam = lam + c * residual
    return lam

def update_penalty(c, previous_residual, current_residual, gamma, beta):
    if torch.linalg.vector_norm(current_residual) > gamma * torch.linalg.vector_norm(previous_residual):
        c = beta * c
    return c

def evaluate_residual(model, target, evaluation_size):
    with torch.no_grad():
        x = torch.randn(evaluation_size, 4, dtype = torch.float64)
        z, _ = model(x)
        residual = constraint_residual(z, target)
    return residual

def outer_loop(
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
):
    ual_history = []
    entropy_history = []
    prev_residual = evaluate_residual(model, target, evaluation_size)
    residual_history = [prev_residual]
    lam_history = [lam]
    c_history = [c]

    for _ in range(outer_iterations):
        ual, entropy, _ = inner_loop(model, optimiser, target, lam, c, batch_size, inner_iterations)
        residual = evaluate_residual(model, target, evaluation_size)
        lam = update_multipliers(lam, c, residual)
        c = update_penalty(c, prev_residual, residual, gamma, beta)
        ual_history.extend(ual)
        entropy_history.extend(entropy)
        residual_history.append(residual)
        lam_history.append(lam)
        c_history.append(c)
        print(f"\n--- Epoch {len(c_history) - 1} ---")
        print("Mean entropy:", sum(entropy[-100:]) / len(entropy[-100:]))
        print("Residual:", residual)
        print("Residual norm:", torch.linalg.vector_norm(residual).item())
        print("Lambda:", lam)
        print("Next penalty coefficient:", c)
        prev_residual = residual
    return_tuple = ual_history, entropy_history, residual_history, lam_history, c_history
    return return_tuple



if __name__ == "__main__":
    import math
    import time
    import matplotlib.pyplot as plt
    from realnvp import RealNVP
    from initialisation import initialise_flow

    torch.manual_seed(42)

    # Hyperparameters
    batch_size = 512
    evaluation_size = 8192
    inner_iterations = 1000
    outer_iterations = 10
    lr = 1e-3
    gamma = 0.5
    beta = 2.
    c = 1.

    lam = torch.zeros(4, dtype=torch.float64)

    target = torch.tensor([
        0.,
        2 * torch.pi,
        0.25 ** 2,
        (torch.pi / 5) ** 2
    ], dtype=torch.float64)

    # Gaussian initialisation
    print("--- Gaussian initialisation ---")

    model = RealNVP().double()
    initialise_flow(model, sigma=2.)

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

    losses, entropies, residuals, lambdas, penalties = histories

    # Convert histories into tensors
    losses = torch.tensor(losses, dtype=torch.float64)
    entropies = torch.tensor(entropies, dtype=torch.float64)
    residuals = torch.stack(residuals)
    lambdas = torch.stack(lambdas)
    penalties = torch.tensor(penalties, dtype=torch.float64)

    residual_norms = torch.linalg.vector_norm(residuals, dim=1)

    # History validation
    print("\n--- History validation ---")

    print("Loss shape:", losses.shape)
    print("Entropy shape:", entropies.shape)
    print("Residual shape:", residuals.shape)
    print("Lambda shape:", lambdas.shape)
    print("Penalty shape:", penalties.shape)

    print("\n--- Numerical validation ---")

    print("Finite losses:", torch.isfinite(losses).all().item())
    print("Finite entropies:", torch.isfinite(entropies).all().item())
    print("Finite residuals:", torch.isfinite(residuals).all().item())
    print("Finite multipliers:", torch.isfinite(lambdas).all().item())
    print("Finite penalties:", torch.isfinite(penalties).all().item())

    # Independent final evaluation
    print("\n--- Independent final evaluation ---")

    with torch.no_grad():
        x = torch.randn(50000, 4, dtype=torch.float64)
        z, log_det = model(x)

        final_entropy = estimate_entropy(log_det, z.shape[1])
        final_residual = constraint_residual(z, target)
        achieved = final_residual + target

    print("Target:", target)
    print("Achieved:", achieved)
    print("Final residual:", final_residual)
    print("Final entropy:", final_entropy.item())
    print("Maximum possible entropy:", 4 * math.log(20))

    print("Initial residual norm:", residual_norms[0].item())
    print("Final residual norm:",
          torch.linalg.vector_norm(final_residual).item())

    print("Final lambda:", lambdas[-1])
    print("Final c:", penalties[-1].item())

    print("Bounded support:", (z.abs() < 10).all().item())
    print("Finite outputs:", torch.isfinite(z).all().item())
    print("Training time:", round(elapsed, 2), "seconds")

    # Save trained model
    torch.save(model.state_dict(), "epi_model.pt")
    print("\nModel saved.")

    # Convergence plots
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    epochs = range(outer_iterations + 1)

    labels = [
        "Mean alpha",
        "Mean beta",
        "Second moment alpha",
        "Squared beta deviation"
    ]

    # Entropy
    axes[0, 0].plot(entropies.numpy(), alpha=0.35)

    rolling_entropy = entropies.unfold(0, 100, 1).mean(dim=1)

    axes[0, 0].plot(
        range(99, len(entropies)),
        rolling_entropy.numpy(),
        color="navy"
    )

    axes[0, 0].set_title("Differential entropy")
    axes[0, 0].set_xlabel("Gradient update")
    axes[0, 0].set_ylabel("Entropy (nats)")

    # Residual norm
    axes[0, 1].semilogy(epochs, residual_norms.numpy(), "o-")
    axes[0, 1].set_title("Constraint residual norm")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Euclidean norm")

    # Individual residuals
    for i in range(4):
        axes[1, 0].semilogy(
            epochs,
            residuals[:, i].abs().numpy(),
            "o-",
            label=labels[i]
        )

    axes[1, 0].set_title("Absolute constraint residuals")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()

    # Multipliers
    for i in range(4):
        axes[1, 1].plot(
            epochs,
            lambdas[:, i].numpy(),
            "o-",
            label=labels[i]
        )

    axes[1, 1].set_title("Lagrange multipliers")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()

    # Penalty coefficient
    axes[2, 0].step(
        epochs,
        penalties.numpy(),
        where="post"
    )

    axes[2, 0].set_title("Penalty coefficient")
    axes[2, 0].set_xlabel("Epoch")
    axes[2, 0].set_ylabel("c")

    # Surrogate loss
    axes[2, 1].plot(losses.numpy(), alpha=0.6)
    axes[2, 1].set_title("Gradient surrogate loss")
    axes[2, 1].set_xlabel("Gradient update")
    axes[2, 1].set_yscale("symlog")

    for ax in axes.flat:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("epi_convergence.png", dpi=200)
    plt.show()