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
    # Load model and generate samples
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
    # Connectivity analysis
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
    # Eigenvalue analysis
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

       # -----------------------------------------
    # Figure configuration
    # -----------------------------------------

    import numpy as np

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42
    })

    blue = "#0072B2"
    red = "#D55E00"

    # -----------------------------------------
    # Figure 1 — Connectivity distributions
    # -----------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    # Diagonal connectivity

    ax = axes[0]

    ax.scatter(
        z[:, 0], z[:, 3],
        s=2,
        alpha=0.06,
        color=blue,
        edgecolors="none",
        rasterized=True
    )

    x = np.linspace(-10, 10, 500)

    # Contours of u = (z1 + z4) / 2
    ax.plot(
        x, -x,
        color=red,
        linewidth=1.8,
        label=r"$u=0$"
    )

    for level, style in [(0.25, "--"), (0.50, ":")]:
        for sign in [-1, 1]:
            ax.plot(
                x, -x + 2 * sign * level,
                color="black",
                linestyle=style,
                linewidth=1.3,
                alpha=0.75,
                label=(
                    rf"$|u|={level:.2f}$"
                    if sign == 1 else None
                )
            )

    ax.set_xlabel(r"$z_1$")
    ax.set_ylabel(r"$z_4$")

    ax.set_title(
        "(a) Diagonal connectivity",
        loc="left",
        fontweight="bold",
        pad=12
    )

    ax.legend(loc="upper right", frameon=False)

    # Off-diagonal connectivity

    ax = axes[1]

    ax.scatter(
        z[:, 1], z[:, 2],
        s=2,
        alpha=0.06,
        color=blue,
        edgecolors="none",
        rasterized=True
    )

    # Maximum attainable frequency of 1 Hz
    boundary = (2 * np.pi) ** 2 / 10

    x_neg = np.linspace(-10, -boundary, 500)
    x_pos = np.linspace(boundary, 10, 500)

    for i, x in enumerate([x_neg, x_pos]):
        ax.plot(
            x, -(2 * np.pi) ** 2 / x,
            color=red,
            linestyle="--",
            linewidth=1.8,
            label=r"$f_{\max}=1$ Hz" if i == 0 else None
        )

    ax.set_xlabel(r"$z_2$")
    ax.set_ylabel(r"$z_3$")

    ax.set_title(
        "(b) Off-diagonal connectivity",
        loc="left",
        fontweight="bold",
        pad=12
    )

    ax.legend(loc="upper right", frameon=False)

    for ax in axes:
        ax.set_xlim(-10, 10)
        ax.set_ylim(-10, 10)
        ax.set_aspect("equal")
        ax.set_axisbelow(True)

        ax.grid(
            linestyle="--",
            linewidth=0.7,
            alpha=0.3
        )

    fig.tight_layout()

    fig.savefig(
        "connectivity.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        "connectivity.pdf",
        dpi=300,
        bbox_inches="tight"
    )

    # -----------------------------------------
    # Figure 2 — Eigenvalue distributions
    # -----------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Eigenvalues in the complex plane

    ax = axes[0]

    ax.scatter(
        eigenvalues.real.flatten(),
        eigenvalues.imag.flatten(),
        s=2,
        alpha=0.06,
        color=blue,
        edgecolors="none",
        rasterized=True
    )

    ax.scatter(
        [0, 0],
        [2 * np.pi, -2 * np.pi],
        color=red,
        marker="x",
        s=100,
        linewidth=2,
        label=r"Target pair $\pm 2\pi i$",
        zorder=4
    )

    ax.axvline(
        0, color="black",
        linestyle="--", linewidth=1, alpha=0.7
    )

    ax.axhline(
        0, color="black",
        linestyle="--", linewidth=1, alpha=0.7
    )

    ax.set_xlabel(r"$\mathrm{Re}(\lambda)$")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda)$")

    ax.set_title(
        "(a) Eigenvalues in the complex plane",
        loc="left",
        fontweight="bold",
        pad=12
    )

    ax.legend(loc="upper right", frameon=False)

    # Growth rate distribution

    ax = axes[1]

    ax.hist(
        alpha.numpy(),
        bins=100,
        density=True,
        color=blue,
        alpha=0.85
    )

    ax.axvline(
        0,
        color=red,
        linestyle="--",
        linewidth=1.8,
        label="Target mean"
    )

    ax.text(
        0.96, 0.82,
        rf"$\hat{{\mu}}={alpha.mean().item():.4f}$"
        "\n"
        rf"$\hat{{\sigma}}={alpha.std().item():.4f}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=12
    )

    ax.set_xlabel(r"Growth rate $\alpha$")
    ax.set_ylabel("Probability density")

    ax.set_title(
        "(b) Growth rate distribution",
        loc="left",
        fontweight="bold",
        pad=12
    )

    ax.legend(loc="upper right", frameon=False)

    # Frequency distribution

    ax = axes[2]

    frequency = beta / (2 * torch.pi)

    ax.hist(
        frequency.numpy(),
        bins=100,
        density=True,
        color=blue,
        alpha=0.85
    )

    ax.axvline(
        1,
        color=red,
        linestyle="--",
        linewidth=1.8,
        label="Target mean"
    )

    ax.text(
        0.04, 0.82,
        rf"$\hat{{\mu}}={frequency.mean().item():.4f}$"
        "\n"
        rf"$\hat{{\sigma}}={frequency.std().item():.4f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Histogram density")

    ax.set_title(
        "(c) Frequency distribution",
        loc="left",
        fontweight="bold",
        pad=12
    )

    ax.legend(loc="upper left", frameon=False)

    for ax in axes:
        ax.set_axisbelow(True)

        ax.grid(
            linestyle="--",
            linewidth=0.7,
            alpha=0.3
        )

    fig.tight_layout()

    fig.savefig(
        "eigenvalues.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        "eigenvalues.pdf",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()