import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def plot_mean_ci(args, lags, within_mean, within_ci, across_mean, across_ci):
    label_fs = 16
    tick_fs = 14
    title_fs = 18
    legend_fs = 13

    plt.figure(figsize=(9, 5.5))
    x = np.array(lags)
    palette = sns.color_palette("deep")
    within_color = palette[0]
    across_color = palette[3]

    plt.plot(
        x,
        within_mean,
        color=within_color,
        marker="o",
        label="Within (autocorrelation)",
    )
    plt.fill_between(
        x,
        within_mean - within_ci,
        within_mean + within_ci,
        color=within_color,
        alpha=0.2,
    )

    plt.plot(
        x,
        across_mean,
        color=across_color,
        marker="o",
        label="Across (cross-correlation)",
    )
    plt.fill_between(
        x,
        across_mean - across_ci,
        across_mean + across_ci,
        color=across_color,
        alpha=0.2,
    )

    plt.axhline(0.0, linestyle="--", color="black", linewidth=1)
    plt.xlabel("Lag k", fontsize=label_fs)
    plt.ylabel("Estimated Correlation", fontsize=label_fs)
    plt.xticks(x, fontsize=tick_fs)
    plt.yticks(fontsize=tick_fs)
    plt.title(
        f"Estimated Lag Correlations",
        fontsize=title_fs,
    )
    plt.legend(fontsize=legend_fs)
    plt.tight_layout()

    if args.save_path:
        os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
        plt.savefig(args.save_path, dpi=200)
        print(f"Saved figure to: {args.save_path}")
    else:
        plt.show()