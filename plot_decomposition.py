from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


df = pd.read_csv("results/epi_decomposition.csv")
df = df.sort_values("seed").reset_index(drop=True)

seeds = df["seed"].to_numpy()

components = [
    "real_kl",
    "rotation_kl",
    "within_kl"
]

labels = [
    "Real vs oscillatory",
    "Rotation imbalance",
    "Within-region discrepancy"
]

colours = [
    "#D55E00",
    "#E69F00",
    "#0072B2"
]

# Validate decomposition
absolute = df[components].to_numpy()
total = df["total_kl"].to_numpy()

assert np.allclose(
    absolute.sum(axis=1), total,
    rtol=1e-10, atol=1e-12
)

assert np.all(total > 0)
assert np.all(absolute >= 0)

relative = 100 * absolute / total[:, None]

assert np.allclose(relative.sum(axis=1), 100)


# -----------------------------------------
# Figure configuration
# -----------------------------------------

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42
})

fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 8),
    sharex=True
)

width = 0.72


# -----------------------------------------
# (a) Absolute KL decomposition
# -----------------------------------------

ax = axes[0]
bottom = np.zeros(len(seeds))

for i in range(3):
    ax.bar(
        seeds,
        absolute[:, i],
        width=width,
        bottom=bottom,
        color=colours[i],
        label=labels[i],
        edgecolor="none"
    )

    bottom += absolute[:, i]

# Total KL annotations
for seed, value in zip(seeds, total):
    ax.annotate(
        f"{value:.3f}",
        xy=(seed, value),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10
    )

ax.set_title(
    "(a) KL divergence from the maximum-entropy benchmark",
    loc="left",
    fontweight="bold",
    pad=12
)

ax.set_ylabel("KL divergence (nats)")
ax.set_ylim(0, 1.13 * total.max())


# -----------------------------------------
# (b) Relative KL decomposition
# -----------------------------------------

ax = axes[1]
bottom = np.zeros(len(seeds))

for i in range(3):
    ax.bar(
        seeds,
        relative[:, i],
        width=width,
        bottom=bottom,
        color=colours[i],
        edgecolor="none"
    )

    bottom += relative[:, i]

# Within-region percentage annotations
for seed, value in zip(seeds, relative[:, 2]):
    ax.text(
        seed,
        100 - value / 2,
        f"{value:.1f}%",
        ha="center",
        va="center",
        color="white",
        fontsize=10,
        fontweight="bold"
    )

ax.set_title(
    "(b) Relative contributions to KL divergence",
    loc="left",
    fontweight="bold",
    pad=12
)

ax.set_ylabel("Contribution to total KL")
ax.set_xlabel("Training seed")
ax.set_ylim(0, 100)
ax.set_yticks(np.arange(0, 101, 20))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.set_xticks(seeds)


# -----------------------------------------
# Shared formatting
# -----------------------------------------

for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.7,
        alpha=0.35
    )
    ax.set_xlim(-0.6, 9.6)

handles, legend_labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    legend_labels,
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.995)
)

fig.tight_layout(rect=[0, 0, 1, 0.945], h_pad=2.0)

Path("figures").mkdir(exist_ok=True)
plt.savefig(
    "figures/kl_decomposition.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    "figures/kl_decomposition.pdf",
    bbox_inches="tight"
)

# -----------------------------------------
# Figure 2 — Rotation vs within-region KL
# -----------------------------------------

rotation = df["rotation_kl"].to_numpy()
within = df["within_kl"].to_numpy()

fig, ax = plt.subplots(figsize=(8, 5.5))

ax.scatter(
    rotation,
    within,
    s=90,
    color="#0072B2",
    edgecolor="white",
    linewidth=1,
    zorder=3
)

# Annotate individual seeds
offsets = {
    3: (8, -12),
    7: (-15, 5),
    8: (7, 7)
}

for seed, x, y in zip(seeds, rotation, within):
    ax.annotate(
        str(seed),
        xy=(x, y),
        xytext=offsets.get(seed, (7, 5)),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold"
    )

ax.set_xscale("log")

ax.set_xlabel(
    r"Rotation imbalance $D_{\mathrm{rotation}}$ (nats)"
)

ax.set_ylabel(
    r"Within-region discrepancy $D_{\mathrm{within}}$ (nats)"
)

ax.set_title(
    "Rotation imbalance and within-region discrepancy",
    loc="left",
    fontweight="bold",
    pad=15
)

ax.set_ylim(0, 1.12 * within.max())
ax.margins(x=0.1)

ax.set_axisbelow(True)

ax.grid(
    which="major",
    linestyle="--",
    linewidth=0.7,
    alpha=0.35
)

ax.grid(
    which="minor",
    axis="x",
    linestyle=":",
    linewidth=0.5,
    alpha=0.2
)

fig.tight_layout()

plt.savefig(
    "figures/kl_rotation_within.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    "figures/kl_rotation_within.pdf",
    bbox_inches="tight"
)

# -----------------------------------------
# Descriptive correlation analysis
# -----------------------------------------

from scipy.stats import pearsonr, spearmanr

pearson = pearsonr(rotation, within)
spearman = spearmanr(rotation, within)

print("\n--- Correlation analysis ---")
print(f"Pearson correlation:  {pearson.statistic:.6f}")
print(f"Spearman correlation: {spearman.statistic:.6f}")

# Leave-one-out sensitivity analysis
print("\n--- Leave-one-out correlations ---")

for seed in seeds:
    mask = seeds != seed

    p = pearsonr(rotation[mask], within[mask])
    s = spearmanr(rotation[mask], within[mask])

    print(
        f"Excluded seed {seed}: "
        f"Pearson = {p.statistic: .4f}, "
        f"Spearman = {s.statistic: .4f}"
    )

plt.show()