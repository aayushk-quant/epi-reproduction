from pathlib import Path
import torch

def simulate_dynamics(A, x0, t):
    dynamics = torch.linalg.matrix_exp(t * A) @ x0
    return dynamics

def simulate_trajectory(A, x0, times):
    trajectory = []
    for t in times:
        dynamic = simulate_dynamics(A, x0, t)
        trajectory.append(dynamic)
    trajectory = torch.stack(trajectory, dim = 0)
    return trajectory

if __name__ == "__main__":
    A = torch.tensor([
        [0., -2 * torch.pi],
        [2 * torch.pi, 0.]
    ], dtype=torch.float64)

    x0 = torch.tensor([1., 0.], dtype=torch.float64)

    for t in [0., 0.25, 0.5, 0.75, 1.]:
        print(t, simulate_dynamics(A, x0, t))

    import matplotlib.pyplot as plt

    times = torch.linspace(0, 5, 1000, dtype=torch.float64)

    trajectory = simulate_trajectory(A, x0, times)

    print("Trajectory shape:", trajectory.shape)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(times, trajectory[:, 0], label="Neuron 1")
    axes[0].plot(times, trajectory[:, 1], label="Neuron 2")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Activity")
    axes[0].set_title("Neuronal activity")
    axes[0].legend()

    axes[1].plot(trajectory[:, 0], trajectory[:, 1])
    axes[1].set_xlabel("Neuron 1")
    axes[1].set_ylabel("Neuron 2")
    axes[1].set_title("Phase portrait")
    axes[1].set_aspect("equal")

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()

    from realnvp import RealNVP
    from analyse import sample_flow

    torch.manual_seed(42)

    model = RealNVP().double()
    model.load_state_dict(
        torch.load("results/epi_model.pt", weights_only=True)
    )
    model.eval()

    z, alpha, beta = sample_flow(model, 6)

    matrices = z.reshape(6, 2, 2)

    x0 = torch.tensor([1., 0.], dtype=torch.float64)
    times = torch.linspace(0, 5, 1000, dtype=torch.float64)

    trajectories = []

    for A in matrices:
        trajectory = simulate_trajectory(A, x0, times)
        trajectories.append(trajectory)

    trajectories = torch.stack(trajectories, dim=0)

    print(trajectories.shape)
    print("Growth rates:", alpha)
    print("Frequencies:", beta / (2 * torch.pi))

    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42
    })

    blue = "#0072B2"
    red = "#D55E00"

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))

    for i in range(6):

        row = i // 2
        col = (i % 2) * 2

        trajectory = trajectories[i]

        a = alpha[i].item()
        f = beta[i].item() / (2 * torch.pi)

        # Determine rotation direction

        if beta[i].item() == 0:
            rotation = "Non-oscillatory"
        elif matrices[i, 1, 0].item() > 0:
            rotation = "Anticlockwise"
        else:
            rotation = "Clockwise"

        # -----------------------------------------
        # Neuronal activity
        # -----------------------------------------

        ax = axes[row, col]

        ax.plot(
            times, trajectory[:, 0],
            color=blue,
            linewidth=1.5
        )

        ax.plot(
            times, trajectory[:, 1],
            color=red,
            linewidth=1.5
        )

        ax.set_title(
            rf"System {i+1}: $\alpha={a:.3f}$, "
            rf"$f={f:.3f}$ Hz",
            loc="left",
            fontweight="bold",
            pad=10
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Activity")
        ax.set_xlim(0, 5)

        # -----------------------------------------
        # Phase portrait
        # -----------------------------------------

        ax = axes[row, col + 1]

        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color=blue,
            linewidth=1.3
        )

        # Start and end markers

        ax.scatter(
            trajectory[0, 0],
            trajectory[0, 1],
            facecolors="white",
            edgecolors=blue,
            linewidths=1.5,
            s=45,
            zorder=5
        )

        ax.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            color=red,
            s=45,
            zorder=5
        )

        # Direction of motion

        if beta[i].item() > 0:

            j = int(0.75 * len(trajectory))
            k = j + 8

            ax.annotate(
                "",
                xy=(
                    trajectory[k, 0].item(),
                    trajectory[k, 1].item()
                ),
                xytext=(
                    trajectory[j, 0].item(),
                    trajectory[j, 1].item()
                ),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": blue,
                    "lw": 1.5,
                    "mutation_scale": 14,
                    "shrinkA": 0,
                    "shrinkB": 0
                },
                zorder=6
            )

        ax.set_title(
            f"Phase portrait ({rotation})",
            loc="left",
            pad=10
        )

        ax.set_xlabel("Neuron 1")
        ax.set_ylabel("Neuron 2")
        ax.set_aspect("equal")

    # -----------------------------------------
    # Consistent grid styling
    # -----------------------------------------

    for ax in axes.flat:

        ax.set_axisbelow(True)

        ax.grid(
            linestyle="--",
            linewidth=0.7,
            alpha=0.3
        )

    # -----------------------------------------
    # Shared legend
    # -----------------------------------------

    handles = [
        Line2D(
            [0], [0],
            color=blue,
            linewidth=1.5,
            label="Neuron 1"
        ),
        Line2D(
            [0], [0],
            color=red,
            linewidth=1.5,
            label="Neuron 2"
        ),
        Line2D(
            [0], [0],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=blue,
            markeredgewidth=1.5,
            markersize=7,
            linestyle="none",
            label="Initial state"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color=red,
            markersize=7,
            linestyle="none",
            label="Final state"
        )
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
        "figures/learned_dynamics.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        "figures/learned_dynamics.pdf",
        bbox_inches="tight"
    )

    plt.show()