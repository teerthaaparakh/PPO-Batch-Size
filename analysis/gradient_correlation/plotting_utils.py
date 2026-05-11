import seaborn as sns
import matplotlib.pyplot as plt

def plot_distributions_grid(results, global_step):
    """
    results: dict[lag] -> (within, across)
    global_step: str or int
    """

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    within_color = "#403369"
    across_color = sns.color_palette('tab20')[2]#sns.color_palette("hot")[4]
    subplot_title_fs = 14
    label_fs = 14
    tick_fs = 12
    legend_fs = 14
    suptitle_fs = 16

    for ax, (lag, (within, across)) in zip(axes, results.items()):
        ax.hist(
            within,
            bins=50,
            alpha=0.9,
            density=True,
            label="Within trajectory",
            color=within_color
        )
        ax.hist(
            across,
            bins=50,
            alpha=0.6,
            density=True,
            label="Across trajectories",
            color=across_color
        )

        ax.axvline(0, color="black", linestyle="--", linewidth=1)

        # Subplot title / caption
        ax.set_title(f"Lag k = {lag}", fontsize=subplot_title_fs)
        # ax.set_ylim(0, 1200)
        ax.set_xlabel("Correlation", fontsize=label_fs)
        ax.set_ylabel("Density", fontsize=label_fs)
        ax.tick_params(axis="both", labelsize=tick_fs)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        fontsize=legend_fs,
        frameon=False
    )

    # Global figure title
    fig.suptitle(
        f"Gradient auto/cross-correlation distributions \n (global step = {global_step})",
        fontsize=suptitle_fs,
        y=0.98
    )

    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    plt.show()
