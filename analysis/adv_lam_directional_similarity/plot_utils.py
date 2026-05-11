from matplotlib import pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm
import numpy as np

def plot_cosine_heatmaps(results):
    """
    results: dict[lambda] -> cosine similarity matrix (B x B)
             e.g. {0.0: mat0, 0.95: mat95, 1.0: mat1}
    """

    sns.set_theme(style="white")

    lambdas = list(results.keys())

    fig = plt.figure(figsize=(16, 7))
    gs = GridSpec(
        1, 4,
        width_ratios=[1, 1, 1, 0.04],  # last column = colorbar
        wspace=0.25
    )

    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cax = fig.add_subplot(gs[0, 3])

    cmap = sns.color_palette("RdBu", as_cmap=True)
    norm = TwoSlopeNorm(vmin=-1, vcenter=0.0, vmax=1)

    for ax, lam in zip(axes, lambdas):
        mat = results[lam]

        im = ax.imshow(mat, cmap=cmap, norm=norm)

        num_batches = mat.shape[0]
        ax.set_xticks(range(num_batches))
        ax.set_yticks(range(num_batches))

        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")

        ax.set_xticklabels(range(num_batches), fontsize=12)
        ax.set_yticklabels(range(num_batches), fontsize=12)

        ax.set_xlabel("Batch index", fontsize=14)
        ax.set_ylabel("Batch index", fontsize=14)
        ax.set_title(rf"$\lambda = {lam}$", fontsize=15, pad=18)

        ax.tick_params(axis="y", left=True, labelleft=True)
        ax.spines["left"].set_visible(True)

    # Shared title
    fig.suptitle(
        "Cosine similarity matrix between batch mean gradients",
        fontsize=18,
        y=0.98,
    )

    # Colorbar
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Cosine similarity", fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    fig.subplots_adjust(
        left=0.06,
        right=0.93,
        top=0.85,
        bottom=0.12
    )

    plt.show()



def plot_mean_grad(results):
    """
    results: dict[lambda] -> list or array of cosine similarities
             (e.g., cosine to batch mean, or pairwise cosines)
    """

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    axes = axes.flatten()

    color = sns.color_palette("tab20")[2]

    for ax, (lam, sims) in zip(axes, results.items()):
        sims = np.asarray(sims)

        ax.hist(
            sims,
            bins=40,
            alpha=0.85,
            color=color,
            edgecolor="white",
        )

        ax.axvline(0, color="black", linestyle="--", linewidth=1)

        ax.set_title(rf"$\lambda = {lam}$", fontsize=14)
        ax.set_xlabel("Cosine similarity", fontsize=12)
        ax.tick_params(axis="both", labelsize=11)

    axes[0].set_ylabel("Count", fontsize=12)

    fig.suptitle(
        "Cosine similarity of per-sample gradients to the batch mean gradient",
        fontsize=16,
        y=0.98,
    )

    plt.tight_layout()
    plt.show()