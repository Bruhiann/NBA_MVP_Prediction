import pandas as pd
import numpy as np


def normalize_probs_by_season(df: pd.DataFrame, prob_col: str = "mvp_prob") -> pd.DataFrame:
    """
    Normalize MVP probabilities within each season so they sum to 1.
    Makes the prob interpretable as 'share of MVP likelihood'.
    """
    df = df.copy()
    df[prob_col] = df.groupby("season")[prob_col].transform(
        lambda x: x / x.sum() if x.sum() > 0 else x
    )
    return df


def top_n_by_season(df: pd.DataFrame, n: int = 5, prob_col: str = "mvp_prob") -> pd.DataFrame:
    """Return the top N MVP candidates for each season."""
    return (
        df.sort_values(prob_col, ascending=False)
        .groupby("season")
        .head(n)
        .sort_values(["season", prob_col], ascending=[True, False])
        .reset_index(drop=True)
    )


def predict_current_season(model, features: list[str], df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a trained final model, predict MVP probabilities for a new season's data.
    df should be a cleaned + engineered DataFrame for a single season.
    Returns df with a 'mvp_prob' column added, sorted by probability.
    """
    X = df[features].fillna(0)
    probs = model.predict_proba(X)[:, 1]
    df = df.copy()
    df["mvp_prob"] = probs
    df = normalize_probs_by_season(df)
    return df.sort_values("mvp_prob", ascending=False).reset_index(drop=True)
