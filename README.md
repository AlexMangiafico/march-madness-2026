# March Madness 2026 - Kaggle Competition Entry

A machine learning pipeline for predicting NCAA March Madness tournament outcomes, built for the [Kaggle March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) competition.

## Approach

### Rating System
The core of the model is a custom **iterative rating system** that calculates per-team "creation" and "prevention" ratings across 13 advanced metrics:

- Scoring, possessions, FG%, 3PT%, free throw rate, offensive rebounding %
- Assist %, points per possession, turnovers/steals/blocks per possession, personal fouls per possession

Each team starts with league-average ratings. The system then iterates over every regular season game, adjusting each team's ratings based on how they performed relative to their opponent's strength. Adjustments are weighted more heavily for games later in the season. This produces opponent-adjusted offensive and defensive profiles for every team.

### Feature Engineering
For each potential matchup, features are constructed as the **difference** between the two teams' creation and prevention ratings across all 13 metrics (26 features total). This lets the model learn which statistical edges matter most for predicting wins.

### Models
Four models are trained and ensembled:

| Model | Description |
|-------|-------------|
| **Logistic Regression** | L2-regularized, probability-calibrated baseline |
| **Random Forest** | 500 trees, captures non-linear interactions |
| **Neural Network** | 3-layer network (128-64-32) with dropout, trained with early stopping |
| **XGBoost** | Gradient-boosted trees with tuned hyperparameters |

The final ensemble averages predictions from LR, XGBoost, and the neural network (RF was excluded as it had the worst cross-validated log loss).

### Post-Model Adjustments
- **Injury adjustments**: Late-season injuries to key players (Duke, UNC) are accounted for by applying a log-odds shift to all games involving those teams. The shift magnitude was calibrated against ESPN BPI first-round lines.
- **1/2 seed R1 boost**: All 1-vs-16 and 2-vs-15 first round matchups are set to 100% for the favorite, since these are near-certainties that the model already predicts at 98-99%+.

## Project Structure

```
src/
  main.py          # Pipeline orchestrator
  data_loader.py   # Loads and preprocesses raw game data
  metrics.py       # Advanced basketball metric calculations
  ratings.py       # Iterative team rating system
  train.py         # Feature engineering and model training
  model.py         # Model save/load utilities
  predict.py       # Generates predictions and Kaggle submissions
  simulate.py      # Monte Carlo tournament bracket simulation
  visualize.py     # Bracket and heatmap visualizations
  backtest.py      # Historical accuracy evaluation

notebooks/         # Exploratory analysis and prototyping
stored_csvs/       # Generated predictions and submission files
kaggle_data/       # Raw competition data (not tracked in git)
models/            # Trained model files (not tracked in git)
```

## Running

1. Download the competition data from Kaggle and place it in `kaggle_data/`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the full pipeline:
```bash
python -m src.main
```

This will:
- Calculate advanced metrics from raw game data
- Build iterative team ratings
- Train all four models
- Generate predictions for all possible tournament matchups
- Produce Kaggle submission files in `stored_csvs/`

## Results

The model's most likely 2026 bracket:

- **Final Four**: Duke, Florida, Michigan, Arizona
- **Championship**: Duke vs Michigan
- **Champion**: Michigan (22%)

Cross-validated log loss on training data:
- LR: 0.487 (men) / 0.418 (women)
- RF: 0.515 / 0.457
- NN: 0.49 (test loss)
- XGB: ~0.50

## Key Files

- `stored_csvs/ensemble_submission_injury_adjusted.csv` - Final Kaggle submission
- `stored_csvs/bracket_visualization.png` - Visual bracket with probabilities
- `src/ratings.py` - The iterative rating engine (most novel component)
- `src/train.py` - Model training with feature engineering
