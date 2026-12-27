from pathlib import Path
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_convergence(
    losses, entropies, residuals,
    lambdas, penalties, inner_iterations
):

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

    colours = [
        blue,
        red,
        "#009E73",
        "#CC79A7"
    ]

    labels = [
        r"$\mathbb{E}[\alpha]$",
        r"$\mathbb{E}[\beta]$",
        r"$\mathbb{E}[\alpha^2]$",
        r"$\mathbb{E}[(\beta-2\pi)^2]$"
    ]

    residual_norms = torch.linalg.vector_norm(
        residuals, dim=1
    )

    residual_epochs = range(len(residuals))
    lambda_epochs = range(len(lambdas))
    penalty_epochs = range(len(penalties))

    fig, axes = plt.subplots(
        3, 2, figsize=(14, 12)
    )

    # -----------------------------------------
    # (a) Differential entropy
    # -----------------------------------------

    ax = axes[0, 0]

    ax.plot(
        entropies.numpy(),
        color=blue,
        alpha=0.2,
        linewidth=0.7,
        rasterized=True,
        label="Batch estimate"
    )

    window = min(100, len(entropies))

    rolling_entropy = entropies.unfold(
        0, window, 1
    ).mean(dim=1)

    ax.plot(
        range(window - 1, len(entropies)),
        rolling_entropy.numpy(),
        color=blue,
        linewidth=1.5,
        label="100-update rolling mean"
    )

    ax.axhline(
        7.041735657144,
        color=red,
        linestyle="--",
        linewidth=1.5,
        label="Constrained entropy benchmark"
    )

    ax.set_xlabel("Gradient update")
    ax.set_ylabel("Entropy (nats)")
    ax.legend(frameon=False, fontsize=10)

    # -----------------------------------------
    # (b) Constraint residual norm
    # -----------------------------------------

    ax = axes[0, 1]

    ax.semilogy(
        residual_epochs,
        residual_norms.numpy(),
        "o-",
        color=blue,
        markersize=4
    )

    ax.set_xlabel("Completed outer epochs")
    ax.set_ylabel(r"$\|R\|_2$")

    # -----------------------------------------
    # (c) Absolute constraint residuals
    # -----------------------------------------

    ax = axes[1, 0]

    for i in range(4):

        ax.semilogy(
            residual_epochs,
            residuals[:, i].abs().numpy(),
            "o-",
            color=colours[i],
            markersize=4
        )

    ax.set_xlabel("Completed outer epochs")
    ax.set_ylabel("Absolute residual")

    # -----------------------------------------
    # (d) Lagrange multipliers
    # -----------------------------------------

    ax = axes[1, 1]

    for i in range(4):

        ax.plot(
            lambda_epochs,
            lambdas[:, i].numpy(),
            "o-",
            color=colours[i],
            markersize=4
        )

    ax.axhline(
        0, color="black",
        linewidth=0.8, alpha=0.4
    )

    ax.set_xlabel("Completed outer epochs")
    ax.set_ylabel(r"Multiplier $\lambda_i$")

    # -----------------------------------------
    # (e) Penalty coefficient
    # -----------------------------------------

    ax = axes[2, 0]

    ax.step(
        penalty_epochs,
        penalties.numpy(),
        where="post",
        marker="o",
        markersize=4,
        color=blue
    )

    ax.set_xlabel("Completed outer epochs")
    ax.set_ylabel(r"Penalty coefficient $c$")
    ax.set_yscale("log")

    # -----------------------------------------
    # (f) Gradient surrogate loss
    # -----------------------------------------

    ax = axes[2, 1]

    ax.plot(
        losses.numpy(),
        color=blue,
        alpha=0.6,
        linewidth=0.7,
        rasterized=True
    )

    ax.set_xlabel("Gradient update")
    ax.set_ylabel("Surrogate loss")
    ax.set_yscale("symlog")

    # -----------------------------------------
    # Panel titles and styling
    # -----------------------------------------

    titles = [
        "(a) Differential entropy",
        "(b) Constraint residual norm",
        "(c) Absolute constraint residuals",
        "(d) Lagrange multipliers",
        "(e) Penalty coefficient",
        "(f) Gradient surrogate loss"
    ]

    for ax, title in zip(axes.flat, titles):

        ax.set_title(
            title,
            loc="left",
            fontweight="bold",
            pad=12
        )

        ax.set_axisbelow(True)

        ax.grid(
            linestyle="--",
            linewidth=0.7,
            alpha=0.3
        )

    # Outer epoch boundaries

    for ax in [axes[0, 0], axes[2, 1]]:

        for boundary in range(
            inner_iterations,
            len(entropies),
            inner_iterations
        ):

            ax.axvline(
                boundary - 0.5,
                color="grey",
                linewidth=0.6,
                alpha=0.25
            )

    # Shared constraint legend

    handles = [
        Line2D(
            [0], [0],
            color=colours[i],
            marker="o",
            markersize=4,
            label=labels[i]
        )
        for i in range(4)
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=12
    )

    fig.tight_layout(rect=[0, 0.045, 1, 1])

    Path("figures").mkdir(exist_ok=True)
    fig.savefig(
        "figures/epi_convergence.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        "figures/epi_convergence.pdf",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":

    history = torch.load(
        "results/epi_history.pt",
        weights_only=True
    )

    plot_convergence(
        history["losses"],
        history["entropies"],
        history["residuals"],
        history["lambdas"],
        history["penalties"],
        history["inner_iterations"]
    )