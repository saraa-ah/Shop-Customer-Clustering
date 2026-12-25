"""Shared charts embedded in the six notebooks."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, FormatStrFormatter
from .experiment import INCOME, SCORE, SEEDS, METHODS, assign, align

INK, MUTED, GRID = "#122F46", "#486074", "#DFE7EC"
TEAL, BLUE, ORANGE, VIOLET, ROSE = "#007C75", "#305DA8", "#C3541A", "#7651AC", "#A6456A"
COLORS = [TEAL, BLUE, ORANGE, VIOLET, ROSE, "#A28B0A", "#187687", "#486733", "#7B4D38", INK]
NAMES = ["Full GD", "SGD", "Mini-batch GD", "RMSProp", "Adam"]
METHOD_COLORS = [BLUE, ORANGE, TEAL, VIOLET, ROSE]


def axes(title, ylabel, ax, grid="y"):
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel, color=MUTED, labelpad=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6, labelsize=9, colors=MUTED)
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def income_axis(ax):
    ax.set_xlim(-5000, 195000)
    ax.set_xticks([0, 40000, 80000, 120000, 160000, 190000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    ax.set_xlabel("Annual income", color=MUTED, labelpad=8)


def explore(clean):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    for axis, feat, title, color in [(a, INCOME, "Annual income", BLUE),
                                     (b, SCORE, "Spending score", TEAL)]:
        axes(title, "Customers", axis)
        axis.hist(clean[feat], bins=18, color=color, edgecolor="white", linewidth=1.3)
        axis.axvline(clean[feat].median(), ls="--", lw=1.8, color=INK, label="Median")
        axis.legend(frameon=False, fontsize=9, loc="upper left")
        axis.set_ylim(0, axis.get_ylim()[1] * 1.18)
    income_axis(a)
    b.set_xlabel("Score (1–100)", color=MUTED, labelpad=8)
    return fig


def selection(table, x):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    best = table.loc[table.silhouette.idxmax()]
    # A single cluster has a defined sum of squares but no comparison cluster.
    one_center = np.sum((x - x.mean(axis=0)) ** 2)
    for axis, y, title, label, color in [
        (a, "silhouette", "Silhouette peaks at k = " + str(int(best.k)), "Mean silhouette", TEAL),
        (b, "inertia", "Elbow method for within-cluster variation", "Within-cluster sum of squares", BLUE)
    ]:
        axes(title, label, axis)
        ks, values = table.k.to_numpy(), table[y].to_numpy()
        if y == "inertia":
            ks, values = np.r_[1, ks], np.r_[one_center, values]
        axis.plot(ks, values, marker="o", color=color, linewidth=2, markersize=5)
        axis.set_xticks(ks)
        axis.set_xlabel("Number of clusters (k)", color=MUTED, labelpad=8)
        axis.axvline(best.k, alpha=.55, color=MUTED, ls="--", lw=1)
        axis.scatter(best.k, best[y], color=ORANGE, s=70, edgecolor="white", zorder=4)
        axis.margins(y=.21)
    a.annotate(f"{best.silhouette:.4f}", (best.k, best.silhouette), xytext=(10, 4),
               textcoords="offset points", color=ORANGE, weight="bold")
    return fig


def scatter(ax, clean, y, centers, title):
    axes(title, "Spending score", ax, "both")
    for j in np.unique(y):
        pts = clean.loc[y == j]
        ax.scatter(pts[INCOME], pts[SCORE], s=10, c=COLORS[j-1], linewidths=0, alpha=.64)
    for i, (cx, cy) in enumerate(centers):
        ax.text(cx, cy, str(i+1), color="white", fontsize=10, ha="center", va="center",
                weight="bold", bbox=dict(boxstyle="circle,pad=0.35", fc=INK, ec="white", lw=1.4))
    income_axis(ax)
    ax.set_ylim(-4, 105)


def individual(record, clean, x, scaler, reference):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    h = np.array([trial["history"] for trial in record["trials"]])
    c = align(np.array(record["trials"][0]["centers"]), reference)
    axes("Training loss across five starts", "Mean squared distance", a)
    for i, trace in enumerate(h):
        a.plot(trace, color=BLUE, alpha=.23, lw=1.4, label="One start" if i == 0 else None)
    a.plot(h.mean(axis=0), color=TEAL, lw=2.4, label="Mean")
    a.set_xlabel("Epoch", color=MUTED, labelpad=8)
    a.legend(frameon=False, fontsize=9)
    scatter(b, clean, assign(x, c) + 1, scaler.inverse_transform(c),
            f"Final assignments for seed {SEEDS[0]}")
    return fig


def segmentation(clean, labels, centers, values):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.25), layout="constrained",
                                gridspec_kw={"width_ratios": [1.25, 1]})
    scatter(a, clean, labels, centers, "Income and spending by cluster")
    axes("Silhouette for each customer", "Cluster", b, "x")
    start, ticks, names = 0, [], []
    for j in np.unique(labels):
        scores = np.sort(values[labels == j])
        end = start + len(scores)
        b.fill_betweenx(np.arange(start, end), 0, scores, lw=0, color=COLORS[j-1], alpha=.9)
        ticks.append((start+end) / 2)
        names.append(f"{j}  (n={len(scores)})")
        start = end + len(values) * .018
    b.axvline(values.mean(), color=INK, lw=1.6, ls="--")
    b.set_ylim(-6, start)
    b.set_yticks(ticks, names)
    b.set_xlim(min(-.03, values.min()-.01), max(.65, values.max()+.02))
    b.set_xlabel(f"Silhouette  ·  dashed mean = {values.mean():.4f}", color=MUTED, labelpad=8)
    return fig


def convergence(history):
    means = history.groupby(["epoch", "method"]).loss.mean().unstack()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.35))
    fig.subplots_adjust(left=.08, right=.98, bottom=.25, top=.86, wspace=.24)
    for ax, start, title in [(a, 0, "All training passes"), (b, 30, "Final 30 passes, expanded scale")]:
        axes(title, "Mean loss" if start == 0 else "", ax)
        for name, label, color in zip(METHODS, NAMES, METHOD_COLORS):
            series = means.loc[start:, name]
            ax.plot(series.index, series, color=color, lw=1.9, label=label, alpha=.95)
        ax.set_xlim(start, means.index.max())
        ax.set_xlabel("Epoch", color=MUTED, labelpad=6)
        ax.yaxis.set_major_locator(MaxNLocator(6))
    fig.legend(*a.get_legend_handles_labels(), frameon=False, ncol=5, loc="lower center",
               bbox_to_anchor=(.5, .005), fontsize=10)
    return fig


def compare(runs, summary):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.5), layout="constrained", sharey=True)
    for ax, metric, title in [(a, "silhouette", "Silhouette   /   higher is better"),
                              (b, "loss", "Final loss   /   lower is better")]:
        axes(title, "", ax, "x")
        for i, name in enumerate(METHODS):
            scores = runs.loc[runs.method == name, metric].to_numpy()
            mean = summary.loc[summary.method == name, "mean_" + metric].iloc[0]
            color = METHOD_COLORS[i]
            ax.hlines(i, scores.min(), scores.max(), color=color, lw=1, alpha=.65)
            ax.scatter(scores, np.arange(len(scores))*.06 + i-.12, color=color, alpha=.6, s=21)
            ax.scatter(mean, i, color=INK, edgecolor="white", linewidth=.7, marker="D", s=56, zorder=4)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks(range(len(METHODS)), NAMES)
        ax.set_ylim(len(METHODS)-.5, -.5)
        ax.margins(x=.13)
        ax.set_xlabel("Dots show individual starts. Diamonds show the mean.", fontsize=9,
                      color=MUTED, labelpad=9)
    return fig


def show(fig):
    """Embed an identical PNG in Jupyter and the command-line notebook runner."""
    from io import BytesIO
    from IPython.display import Image, display
    with BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=115, bbox_inches="tight", facecolor="white")
        display(Image(data=buffer.getvalue(), width=940))
    plt.close(fig)
