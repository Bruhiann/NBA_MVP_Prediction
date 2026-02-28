import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss


def season_ranking_metrics(df: pd.DataFrame, prob_col: str = "mvp_prob") -> dict:
    """
    Per-season ranking metrics:
      - top1:  did the model rank the actual MVP #1?
      - top3:  was the actual MVP in the top 3?
      - top5:  was the actual MVP in the top 5?
      - mrr:   mean reciprocal rank
    """
    hits_top1, hits_top3, hits_top5, mrrs = [], [], [], []

    for season, group in df.groupby("season"):
        sorted_group = group.sort_values(prob_col, ascending=False).reset_index(drop=True)
        mvp_rows = np.where(sorted_group["mvp"].values == 1)[0]

        if len(mvp_rows) == 0:
            continue 

        true_idx = int(mvp_rows[0])
        hits_top1.append(true_idx == 0)
        hits_top3.append(true_idx < 3)
        hits_top5.append(true_idx < 5)
        mrrs.append(1.0 / (true_idx + 1))

    return {
        "top1_accuracy": round(np.mean(hits_top1), 3),
        "top3_accuracy": round(np.mean(hits_top3), 3),
        "top5_accuracy": round(np.mean(hits_top5), 3),
        "mrr":           round(np.mean(mrrs), 3),
    }


def global_metrics(df: pd.DataFrame, prob_col: str = "mvp_prob") -> dict:
    """AUC and log-loss across all seasons."""
    y_true = df["mvp"].values
    y_prob = df[prob_col].values
    return {
        "auc":     round(roc_auc_score(y_true, y_prob), 4),
        "logloss": round(log_loss(y_true, y_prob), 4),
    }


def per_season_summary(df: pd.DataFrame, prob_col: str = "mvp_prob") -> pd.DataFrame:
    """
    For each season, show: actual MVP, model's #1 pick, and model's rank of the real MVP.
    Useful for a quick sanity check of results.
    """
    rows = []
    for season, group in df.groupby("season"):
        sorted_group = group.sort_values(prob_col, ascending=False).reset_index(drop=True)
        actual_mvp_rows = sorted_group[sorted_group["mvp"] == 1]
        top_pick = sorted_group.iloc[0]["player"]

        if len(actual_mvp_rows) == 0:
            continue

        actual_mvp = actual_mvp_rows.iloc[0]["player"]
        actual_rank = int(actual_mvp_rows.index[0]) + 1
        correct = (top_pick == actual_mvp)

        rows.append({
            "season":      season,
            "actual_mvp":  actual_mvp,
            "model_pick":  top_pick,
            "mvp_rank":    actual_rank,
            "correct":     "✓" if correct else "✗",
        })

    return pd.DataFrame(rows)


def print_full_report(df: pd.DataFrame, prob_col: str = "mvp_prob"):
    """Print a full evaluation report to stdout."""
    print("=" * 50)
    print("  NBA MVP MODEL EVALUATION REPORT")
    print("=" * 50)

    gm = global_metrics(df, prob_col)
    print(f"\nGlobal Metrics:")
    print(f"  AUC:      {gm['auc']}")
    print(f"  Log-Loss: {gm['logloss']}")

    rm = season_ranking_metrics(df, prob_col)
    print(f"\nRanking Metrics (across {df['season'].nunique()} seasons):")
    print(f"  Top-1 Accuracy: {rm['top1_accuracy']*100:.1f}%  (picked the MVP correctly)")
    print(f"  Top-3 Accuracy: {rm['top3_accuracy']*100:.1f}%  (MVP was in top 3)")
    print(f"  Top-5 Accuracy: {rm['top5_accuracy']*100:.1f}%  (MVP was in top 5)")
    print(f"  MRR:            {rm['mrr']:.3f}")

    print(f"\nPer-Season Breakdown:")
    summary = per_season_summary(df, prob_col)
    print(summary.to_string(index=False))
    print("=" * 50)
