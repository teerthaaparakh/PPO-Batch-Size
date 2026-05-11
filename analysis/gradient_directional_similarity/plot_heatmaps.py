import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm
import seaborn as sns
import os
import numpy as np

def plot_batch_cosine_heatmaps(cosine_16x64, cosine_4x256):
    sns.set_theme(style="white")

    fig = plt.figure(figsize=(13, 8))
    gs = GridSpec(
        1, 3,
        width_ratios=[1, 1, 0.04],
        wspace=0.25
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    cmap = sns.color_palette("RdBu", as_cmap=True)
    norm = TwoSlopeNorm(vmin=-1, vcenter=0.0, vmax=1)

    heatmaps = [
        (ax1, cosine_16x64, "num_envs = 16, num_steps = 64"),
        (ax2, cosine_4x256, "num_envs = 4, num_steps = 256"),
    ]

    for ax, mat, title in heatmaps:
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
        ax.set_title(title, fontsize=15, pad=18)

        # Ensure y-ticks are visible
        ax.tick_params(axis="y", left=True, labelleft=True)
        ax.spines["left"].set_visible(True)

    
    

    fig.suptitle(
        "Cosine similarity matrix between batch mean gradients",
        fontsize=18,
        y=0.98,
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.93,
        top=0.85,
        bottom=0.12
    )
    # Colorbar
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Cosine similarity", fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    # Match colorbar height to heatmaps
    # cax.set_position(ax2.get_position())

    

    plt.show()


if __name__ == "__main__":
    # load the cosine matrices from the saved npz file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cosine_16x64 = np.load(os.path.join(script_dir, "matrix_data", "cosine_sim_matrix_16x64.npy"))
    cosine_4x256 = np.load(os.path.join(script_dir, "matrix_data", "cosine_sim_matrix_4x256.npy"))
    plot_batch_cosine_heatmaps(cosine_16x64, cosine_4x256)
