# 🏆 NBA MVP Prediction Model

A machine learning pipeline that predicts NBA MVP award winners using historical player statistics from 2014–2024. The model uses an ensemble of three classifiers trained with leave-one-season-out cross-validation to generate season-normalized MVP probability scores for every player.

---

## Overview

Every season, voters select the NBA's Most Valuable Player based on a combination of individual performance and team success. This project frames MVP prediction as a **ranking problem**: given a season's worth of player statistics, rank every candidate by their likelihood of winning the award.

The model ingests raw NBA box score and advanced stats, engineers a rich feature set, trains three classifiers in a cross-validated ensemble, and outputs a calibrated probability for each player — interpretable as their "share of MVP likelihood" within that season.

---

## Features Used

**Per-game stats:** points, rebounds, assists, steals, blocks, turnovers, minutes

**Efficiency metrics:** True Shooting % (TS%), Effective FG% (eFG%), Usage Rate (USG%)

**Advanced stats:** Win Shares (WS), WS/48, BPM, OBPM, DBPM, VORP, PER

**Composite index:** A custom box score index combining per-game stats with weighted multipliers:
```
box_score_index = PTS + 1.2×REB + 1.5×AST + STL + BLK − TOV
```

---

## Model Architecture

Three sklearn pipelines are trained and ensembled:

| Model | Notes |
|---|---|
| Logistic Regression | Regularized (C=0.1), balanced class weights |
| Random Forest | 300 trees, max depth 5, balanced class weights |
| Gradient Boosting | 200 estimators, learning rate 0.05 |

All models use `StandardScaler` preprocessing. Final predictions are the **average probability across all three models**, then normalized within each season to sum to 1.

**Cross-validation:** `GroupKFold` with seasons as groups — each season is held out once as the test set, ensuring the model never sees future data during training (true leave-one-season-out evaluation).

---

## Project Structure

```
├── data/
│   └── NBA_MVP_2014_2024.csv     # Raw player stats with MVP labels
├── src/
│   ├── clean_engineer.py         # Data cleaning and feature engineering
│   ├── train.py                  # Model definitions and cross-validation
│   ├── eval.py                   # Evaluation metrics and reporting
│   ├── utils.py                  # Probability normalization and helpers
│   └── visualize.py              # Matplotlib visualizations
├── outputs/
│   └── mvp_model_report.png      # Generated charts
├── notebooks/
│   └── 01_explore.ipynb          # Exploratory data analysis
└── run_pipeline.py               # End-to-end pipeline runner
```

---

## Evaluation Metrics

The model is evaluated on ranking quality across all seasons:

- **Top-1 Accuracy** — did the model rank the actual MVP #1?
- **Top-3 / Top-5 Accuracy** — was the actual MVP in the top 3 or 5?
- **MRR (Mean Reciprocal Rank)** — average of 1/rank across seasons
- **AUC & Log-Loss** — global binary classification metrics

---

## Visualizations

The pipeline generates a full report (`outputs/mvp_model_report.png`) including:

- Feature importance rankings from the Random Forest
- Model comparison chart (Top-1 accuracy per model vs. ensemble)
- Top 10 MVP candidates per season with actual winner highlighted in gold

---

## How to Run

**Install dependencies:**
```bash
pip install pandas numpy scikit-learn matplotlib
```

**Run the full pipeline:**
```bash
python run_pipeline.py
```

This will clean and engineer features, run leave-one-season-out cross-validation, print an evaluation report to stdout, train the final model on all data, and save visualizations to `outputs/`.

---

## Tech Stack

- **Python** — pandas, NumPy, scikit-learn, Matplotlib
- **Data source:** Basketball-Reference NBA player stats (2014–2024)
