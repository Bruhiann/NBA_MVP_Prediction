import pandas as pd
import numpy as np


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV and return a clean starting DataFrame."""
    df = pd.read_csv(path)
    # Normalize column names
    df = df.rename(columns={"Year": "season", "Player": "player"})
    return df


def clean_players(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate traded players (keep TOT row), strip whitespace,
    and drop players with very few games (< 20) since they can't
    realistically win MVP.
    """
    df = df.copy()
    df["player"] = df["player"].astype(str).str.strip()

    if "Tm" in df.columns:
        traded_players = df[df["Tm"] == "TOT"]["player"].unique()
        df = df[~((df["player"].isin(traded_players)) & (df["Tm"] != "TOT"))]

    # Drop players with fewer than 20 games — not MVP candidates
    df = df[df["G"] >= 20].copy()

    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all features used for modeling.
    Adds per-game stats, efficiency metrics, and composite indices.
    """
    df = df.copy()
    gp = df["G"].replace({0: np.nan})

    # Per-game stats 
    df["pts_pg"]  = df["PTS"] / gp
    df["reb_pg"]  = df["TRB"] / gp
    df["ast_pg"]  = df["AST"] / gp
    df["stl_pg"]  = df["STL"] / gp
    df["blk_pg"]  = df["BLK"] / gp
    df["tov_pg"]  = df["TOV"] / gp
    df["mpg"]     = df["MP"]  / gp

    # Efficiency
    df["ts_pct"]  = df["TS%"].fillna(df["TS%"].median())
    df["usg_pct"] = df["USG%"].fillna(0)
    df["efg_pct"] = df["eFG%"].fillna(df["eFG%"].median())

    # Advanced stats
    df["ws"]      = df["WS"]
    df["ws48"]    = df["WS/48"].fillna(0)
    df["bpm"]     = df["BPM"]
    df["obpm"]    = df["OBPM"]
    df["dbpm"]    = df["DBPM"]
    df["vorp"]    = df["VORP"]
    df["per"]     = df["PER"].fillna(0)

    # Box score index
    df["box_score_index"] = (
        df["pts_pg"]
        + 1.2 * df["reb_pg"]
        + 1.5 * df["ast_pg"]
        + 1.0 * df["stl_pg"]
        + 1.0 * df["blk_pg"]
        - 1.0 * df["tov_pg"]
    )

    # Games played
    df["gp_frac"] = df["G"] / 82.0

    return df
