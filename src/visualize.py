import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


COLORS = {
    "primary":    "#1d428a",   # NBA blue
    "accent":     "#c8102e",   # NBA red
    "gold":       "#FDB927",   # MVP gold
    "light_gray": "#f0f0f0",
    "dark_gray":  "#333333",
}


def plot_top_candidates(df: pd.DataFrame, season: int, prob_col: str = "mvp_prob",
                        top_n: int = 10, ax=None):
    """Horizontal bar chart of top MVP candidates for a given season."""
    s = (df[df["season"] == season]
         .sort_values(prob_col, ascending=False)
         .head(top_n)
         .iloc[::-1])

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))

    colors = [COLORS["gold"] if mvp == 1 else COLORS["primary"]
              for mvp in s["mvp"].values]

    bars = ax.barh(s["player"], s[prob_col], color=colors, edgecolor="white",
                   linewidth=0.5)

    # Value labels
    for bar, val in zip(bars, s[prob_col]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9, color=COLORS["dark_gray"])

    ax.set_xlabel("MVP Probability (season-normalized)", fontsize=11)
    ax.set_title(f"Top {top_n} MVP Candidates — {season}", fontsize=13,
                 fontweight="bold", color=COLORS["dark_gray"])
    ax.set_xlim(0, s[prob_col].max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)

    gold_patch = mpatches.Patch(color=COLORS["gold"], label="Actual MVP")
    blue_patch = mpatches.Patch(color=COLORS["primary"], label="Candidate")
    ax.legend(handles=[gold_patch, blue_patch], loc="lower right", fontsize=9)

    plt.tight_layout()
    return ax


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15, ax=None):
    """Horizontal bar chart of feature importances."""
    data = importance_df.head(top_n).iloc[::-1]

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(data["feature"], data["importance"],
            color=COLORS["primary"], edgecolor="white")
    ax.set_xlabel("Feature Importance", fontsize=11)
    ax.set_title(f"Top {top_n} Most Important Features", fontsize=13,
                 fontweight="bold", color=COLORS["dark_gray"])
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return ax


def plot_model_comparison(results_df: pd.DataFrame, ax=None):
    """
    Bar chart comparing top-1 accuracy per model using per-season predictions.
    results_df must have columns: season, player, mvp, prob_<model>, mvp_prob
    """
    prob_cols = [c for c in results_df.columns if c.startswith("prob_")]
    model_names = [c.replace("prob_", "") for c in prob_cols] + ["ensemble"]
    all_cols = prob_cols + ["mvp_prob"]

    top1_scores = []
    for col in all_cols:
        hits = []
        for _, group in results_df.groupby("season"):
            top_pick = group.sort_values(col, ascending=False).iloc[0]
            hits.append(int(top_pick["mvp"] == 1))
        top1_scores.append(np.mean(hits))

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    bar_colors = [COLORS["primary"]] * len(prob_cols) + [COLORS["accent"]]
    bars = ax.bar(model_names, [s * 100 for s in top1_scores],
                  color=bar_colors, edgecolor="white", width=0.5)

    for bar, val in zip(bars, top1_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val*100:.0f}%", ha="center", fontsize=10, fontweight="bold")

    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
    ax.set_title("Model Comparison — Top-1 MVP Accuracy", fontsize=13,
                 fontweight="bold", color=COLORS["dark_gray"])
    ax.set_ylim(0, 110)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return ax


def plot_all(results_df: pd.DataFrame, importance_df: pd.DataFrame,
             seasons: list = None, save_path: str = None):
    """
    Master plot: feature importance + model comparison + top candidates
    for up to 4 seasons, all in one figure.
    """
    if seasons is None:
        seasons = sorted(results_df["season"].unique())[-4:]

    n_seasons = len(seasons)
    fig = plt.figure(figsize=(18, 5 * (2 + n_seasons // 2)))
    fig.patch.set_facecolor("white")

    # Row 1: feature importance + model comparison
    ax1 = fig.add_subplot(3, 2, 1)
    ax2 = fig.add_subplot(3, 2, 2)
    plot_feature_importance(importance_df, ax=ax1)
    plot_model_comparison(results_df, ax=ax2)

    # Rows 2+: top candidates per season
    for i, season in enumerate(seasons):
        ax = fig.add_subplot(3, 2, 3 + i)
        plot_top_candidates(results_df, season, ax=ax)

    plt.suptitle("NBA MVP Prediction Model", fontsize=16, fontweight="bold",
                 color=COLORS["dark_gray"], y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")

    return fig
