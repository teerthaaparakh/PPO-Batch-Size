import seaborn as sns
import matplotlib.pyplot as plt


def plot_distributions_grid(results):
    """
    Plots within vs across trajectory Pearson correlation distributions for each lambda.

    Args:
        results: dict[lambda] -> (within_sims, across_sims)
                 e.g. {0.0: ([...], [...]), 1.0: ([...], [...])}
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    within_color = "#403369"
    across_color = sns.color_palette("tab20")[2]

    for ax, (lam, (within, across)) in zip(axes, results.items()):
        ax.hist(
            within,
            bins=50,
            alpha=0.9,
            density=True,
            rwidth=1.0,
            linewidth=0,
            edgecolor="none",
            label="Within trajectory",
            color=within_color,
        )
        ax.hist(
            across,
            bins=50,
            alpha=0.6,
            density=True,
            rwidth=1.0,
            linewidth=0,
            edgecolor="none",
            label="Across trajectories",
            color=across_color,
        )
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(rf"$\lambda = {lam}$", fontsize=14)
        ax.set_xlabel("Pearson correlation", fontsize=14)
        ax.set_ylabel("Density", fontsize=14)
        ax.tick_params(axis="both", labelsize=12)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=14, frameon=False)
    fig.suptitle(
        "Gradient within/across trajectory Pearson correlation distributions",
        fontsize=16,
        y=0.98,
    )
    fig.subplots_adjust(wspace=0.12)
    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    plt.show()
