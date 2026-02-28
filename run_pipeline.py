import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import pandas as pd
from clean_engineer import load_data, clean_players, engineer_features
from train import train_cv, train_final_model, get_feature_importance
from eval import print_full_report
from utils import normalize_probs_by_season, top_n_by_season
import matplotlib
matplotlib.use("Agg")  
from visualize import plot_all


def main():
    # Load + clean
    print("Loading data...")
    df_raw = load_data("data/NBA_MVP_2014_2024.csv")
    df_raw = df_raw.rename(columns={"Year": "season"}) if "Year" in df_raw.columns else df_raw
    df_raw["season"] = df_raw["season"] if "season" in df_raw.columns else df_raw["Year"]

    df_clean = clean_players(df_raw)
    df_feat  = engineer_features(df_clean)

    if "MVP" in df_feat.columns and "mvp" not in df_feat.columns:
        df_feat = df_feat.rename(columns={"MVP": "mvp"})

    print(f"  {len(df_feat)} player-seasons across {df_feat['season'].nunique()} seasons")
    print(f"  {df_feat['mvp'].sum()} MVP labels\n")

    # Cross-validated training
    print("Running cross-validation...")
    results_df = train_cv(df_feat)
    results_df = normalize_probs_by_season(results_df)

    print_full_report(results_df)

    # Top candidates per season
    print("\nTop 3 MVP candidates per season:")
    top3 = top_n_by_season(results_df, n=3)
    print(top3[["season", "player", "mvp", "mvp_prob"]].to_string(index=False))

    # Train final model 
    print("\nTraining final model on full dataset...")
    final_model, features = train_final_model(df_feat)
    importance_df = get_feature_importance(final_model, features)

    print("\nTop 10 most important features:")
    print(importance_df.head(10).to_string(index=False))

    # Save visualizations
    print("\nGenerating visualizations...")
    os.makedirs("outputs", exist_ok=True)
    plot_all(results_df, importance_df, save_path="outputs/mvp_model_report.png")
    print("Done! Check outputs/mvp_model_report.png")


if __name__ == "__main__":
    main()
