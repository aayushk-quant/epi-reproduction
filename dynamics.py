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
        torch.load("epi_model.pt", weights_only=True)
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
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))

    for i in range(6):

        row = i // 2
        col = (i % 2) * 2

        trajectory = trajectories[i]

        a = alpha[i].item()
        f = beta[i].item() / (2 * torch.pi)

        # Neuronal activity
        axes[row, col].plot(
            times, trajectory[:, 0], label="Neuron 1"
        )
        axes[row, col].plot(
            times, trajectory[:, 1], label="Neuron 2"
        )

        axes[row, col].set_title(
            f"System {i+1} | α = {a:.3f}, f = {f:.3f} Hz"
        )

        axes[row, col].set_xlabel("Time (s)")
        axes[row, col].set_ylabel("Activity")
        axes[row, col].grid(alpha=0.3)
        axes[row, col].legend(fontsize=8)

        # Phase portrait
        axes[row, col+1].plot(
            trajectory[:, 0], trajectory[:, 1],
            color="navy"
        )

        axes[row, col+1].scatter(
            trajectory[0, 0], trajectory[0, 1],
            color="green", label="Start", zorder=5
        )

        axes[row, col+1].scatter(
            trajectory[-1, 0], trajectory[-1, 1],
            color="red", label="End", zorder=5
        )

        axes[row, col+1].set_title("Phase portrait")
        axes[row, col+1].set_xlabel("Neuron 1")
        axes[row, col+1].set_ylabel("Neuron 2")
        axes[row, col+1].set_aspect("equal")
        axes[row, col+1].grid(alpha=0.3)
        axes[row, col+1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("learned_dynamics.png", dpi=200)
    plt.show()