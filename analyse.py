import torch
import matplotlib.pyplot as plt
from realnvp import RealNVP
from lds import primary_eigenvalues


def sample_flow(model, n_samples):
    with torch.no_grad():
        x = torch.randn(n_samples, 4, dtype=torch.float64)
        z, _ = model(x)
        alpha, beta = primary_eigenvalues(z)

    return z, alpha, beta


if __name__ == "__main__":

    torch.manual_seed(42)

    # -----------------------------------------
    # 12.8.1 — Load model and generate samples
    # -----------------------------------------

    model = RealNVP().double()

    model.load_state_dict(
        torch.load("epi_model.pt", weights_only=True)
    )

    model.eval()

    n_samples = 50000

    z, alpha, beta = sample_flow(model, n_samples)

    print("\n--- Sample validation ---")
    print("Connectivity shape:", z.shape)
    print("Alpha shape:", alpha.shape)
    print("Beta shape:", beta.shape)
    print("Finite samples:", torch.isfinite(z).all().item())
    print("Bounded support:", (z.abs() < 10).all().item())

    # -----------------------------------------
    # Emergent property statistics
    # -----------------------------------------

    print("\n--- Emergent properties ---")

    print("Mean alpha:", alpha.mean().item())
    print("Mean beta:", beta.mean().item())
    print("Std alpha:", alpha.std().item())
    print("Std beta:", beta.std().item())

    print("Mean frequency (Hz):",
          (beta.mean() / (2 * torch.pi)).item())

    print("Std frequency (Hz):",
          (beta.std() / (2 * torch.pi)).item())

    target = torch.tensor([
        0.,
        2 * torch.pi,
        0.25 ** 2,
        (torch.pi / 5) ** 2
    ], dtype=torch.float64)

    achieved = torch.stack([
        alpha.mean(),
        beta.mean(),
        (alpha ** 2).mean(),
        ((beta - 2 * torch.pi) ** 2).mean()
    ])

    residual = achieved - target

    print("\n--- Constraint validation ---")
    print("Target:", target)
    print("Achieved:", achieved)
    print("Residual:", residual)
    print("Residual norm:", torch.linalg.vector_norm(residual).item())

    # -----------------------------------------
    # 12.8.2 — Connectivity analysis
    # -----------------------------------------

    print("\n--- Connectivity statistics ---")
    print("Mean:", z.mean(dim=0))
    print("Standard deviation:", z.std(dim=0))

    print("\nCovariance matrix:")
    print(torch.cov(z.T))

    print("\nCorrelation matrix:")
    print(torch.corrcoef(z.T))

    # Mode coverage

    mode_1 = (z[:, 1] < 0) & (z[:, 2] > 0)
    mode_2 = (z[:, 1] > 0) & (z[:, 2] < 0)
    neither = ~(mode_1 | mode_2)

    p_mode_1 = mode_1.double().mean()
    p_mode_2 = mode_2.double().mean()
    p_neither = neither.double().mean()

    print("\n--- Mode coverage ---")
    print("Mode 1:", p_mode_1.item())
    print("Mode 2:", p_mode_2.item())
    print("Neither:", p_neither.item())

    print("Mode imbalance:",
          torch.abs(p_mode_1 - p_mode_2).item())

    # -----------------------------------------
    # 12.8.3 — Eigenvalue analysis
    # -----------------------------------------

    beta_hat = (
        1 / n_samples
        * torch.sum((beta > 0).double(), dim=0)
    )

    alpha_positive = (
        1 / n_samples
        * torch.sum((alpha > 0).double(), dim=0)
    )

    alpha_negative = (
        1 / n_samples
        * torch.sum((alpha < 0).double(), dim=0)
    )

    alpha_zero = (
        1 / n_samples
        * torch.sum((alpha == 0).double(), dim=0)
    )

    print("\n--- Dynamical behaviour ---")
    print("Oscillatory systems:", beta_hat.item())
    print("Non-oscillatory systems:", 1 - beta_hat.item())
    print("Growing systems:", alpha_positive.item())
    print("Decaying systems:", alpha_negative.item())
    print("Zero growth rate:", alpha_zero.item())

    # Independent eigenvalue verification

    matrices = z.reshape(n_samples, 2, 2)
    eigenvalues = torch.linalg.eigvals(matrices)

    numerical_alpha = eigenvalues.real.max(dim=1).values
    numerical_beta = eigenvalues.imag.abs().max(dim=1).values

    print("\n--- Eigenvalue verification ---")

    print("Alpha agreement:",
          torch.allclose(alpha, numerical_alpha, atol=1e-8))

    print("Beta agreement:",
          torch.allclose(beta, numerical_beta, atol=1e-8))

    print("Maximum alpha error:",
          torch.abs(alpha - numerical_alpha).max().item())

    print("Maximum beta error:",
          torch.abs(beta - numerical_beta).max().item())

    # -----------------------------------------
    # Figure 1 — Connectivity distributions
    # -----------------------------------------

    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Diagonal connectivity

    axes[0].scatter(
        z[:, 0], z[:, 3],
        s=1, alpha=0.05
    )

    x = np.linspace(-10, 10, 500)

    for alpha_level in [-0.5, -0.25, 0, 0.25, 0.5]:
        axes[0].plot(
            x, -x + 2 * alpha_level,
            color="red" if alpha_level == 0 else "black",
            linestyle="-" if alpha_level == 0 else "--",
            alpha=0.7,
            label=fr"$\alpha={alpha_level}$"
        )

    axes[0].set_xlabel(r"$z_1$")
    axes[0].set_ylabel(r"$z_4$")
    axes[0].set_title("Diagonal connectivity")
    axes[0].legend()

    # Off-diagonal connectivity

    axes[1].scatter(
        z[:, 1], z[:, 2],
        s=1, alpha=0.05
    )

    x_neg = np.linspace(-10, -0.1, 500)
    x_pos = np.linspace(0.1, 10, 500)

    for i, x in enumerate([x_neg, x_pos]):
        axes[1].plot(
            x, -(2 * np.pi)**2 / x,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label="1 Hz boundary" if i == 0 else None
        )

    axes[1].set_xlabel(r"$z_2$")
    axes[1].set_ylabel(r"$z_3$")
    axes[1].set_title("Off-diagonal connectivity")
    axes[1].legend()

    for ax in axes:
        ax.set_xlim(-10, 10)
        ax.set_ylim(-10, 10)
        ax.grid(alpha=0.3)
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig("connectivity.png", dpi=200)

    # -----------------------------------------
    # Figure 2 — Eigenvalue distributions
    # -----------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Complex plane

    axes[0].scatter(
        eigenvalues.real.flatten(),
        eigenvalues.imag.flatten(),
        s=1, alpha=0.05
    )

    axes[0].scatter(
        [0, 0],
        [2 * torch.pi, -2 * torch.pi],
        color="red",
        marker="x",
        s=100,
        label="Target"
    )

    axes[0].axvline(0, color="black", linestyle="--")
    axes[0].axhline(0, color="black", linestyle="--")
    axes[0].set_xlabel(r"Real component $\alpha$")
    axes[0].set_ylabel(r"Imaginary component")
    axes[0].set_title("Eigenvalues in the complex plane")
    axes[0].legend()

    # Growth rate distribution

    axes[1].hist(
        alpha.numpy(),
        bins=100,
        density=True,
        alpha=0.8
    )

    axes[1].axvline(
        0, color="red", linestyle="--",
        label="Target mean"
    )

    axes[1].set_xlabel(r"Growth rate $\alpha$")
    axes[1].set_ylabel("Probability density")
    axes[1].set_title("Growth rate distribution")
    axes[1].legend()

    # Frequency distribution

    frequency = beta / (2 * torch.pi)

    axes[2].hist(
        frequency.numpy(),
        bins=100,
        density=True,
        alpha=0.8
    )

    axes[2].axvline(
        1, color="red", linestyle="--",
        label="Target mean"
    )

    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Probability density")
    axes[2].set_title("Frequency distribution")
    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("eigenvalues.png", dpi=200)

    plt.show()