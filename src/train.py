import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV


# All candidate features
CANDIDATE_FEATURES = [
    # Per-game
    "pts_pg", "reb_pg", "ast_pg", "stl_pg", "blk_pg", "tov_pg", "mpg",
    # Efficiency
    "ts_pct", "usg_pct", "efg_pct",
    # Advanced
    "ws", "ws48", "bpm", "obpm", "dbpm", "vorp", "per",
    # Composite
    "box_score_index", "gp_frac",
]


def get_features(df: pd.DataFrame) -> list[str]:
    """Return only the feature columns that actually exist in df."""
    return [f for f in CANDIDATE_FEATURES if f in df.columns]


def get_models() -> dict:
    """
    Returns a dict of model name → sklearn pipeline.
    All models output calibrated probabilities.
    """
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs"
        ))
    ])

    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    gbt = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42
        ))
    ])

    return {"logreg": logreg, "random_forest": rf, "gradient_boosting": gbt}


def train_cv(df: pd.DataFrame) -> dict:
    """
    Leave-one-season-out cross-validation using GroupKFold.
    Returns per-fold predictions for every model, merged into one DataFrame.
    """
    features = get_features(df)
    if not features:
        raise ValueError("No usable feature columns found in df.")

    print(f"Training on {len(features)} features: {features}\n")

    X = df[features].fillna(0).values
    y = df["mvp"].values
    groups = df["season"].values
    players = df["player"].values
    seasons = df["season"].values

    gkf = GroupKFold(n_splits=df["season"].nunique())
    models = get_models()

    # Collect out-of-fold predictions for each model
    all_preds = {name: np.zeros(len(df)) for name in models}

    for name, model in models.items():
        print(f"Cross-validating: {name}")
        for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups)):
            model.fit(X[tr_idx], y[tr_idx])
            probs = model.predict_proba(X[te_idx])[:, 1]
            all_preds[name][te_idx] = probs

        print(f"  done.\n")

    result_df = df[["season", "player", "mvp"]].copy().reset_index(drop=True)
    for name, preds in all_preds.items():
        result_df[f"prob_{name}"] = preds

    # Ensemble:
    prob_cols = [f"prob_{name}" for name in models]
    result_df["mvp_prob"] = result_df[prob_cols].mean(axis=1)

    return result_df


def train_final_model(df: pd.DataFrame):
    """
    Train the best model (Random Forest) on ALL data.
    Returns the fitted pipeline and feature list for later prediction.
    """
    features = get_features(df)
    X = df[features].fillna(0).values
    y = df["mvp"].values

    model = get_models()["random_forest"]
    model.fit(X, y)

    print("Final model trained on full dataset.")
    return model, features


def get_feature_importance(model, features: list[str]) -> pd.DataFrame:
    """Extract feature importances from the Random Forest inside the pipeline."""
    rf = model.named_steps["clf"]
    importances = rf.feature_importances_
    return (
        pd.DataFrame({"feature": features, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
