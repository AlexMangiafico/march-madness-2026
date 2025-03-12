from src.model import load_model_data
from src.data_loader import load_game_data, preprocess_games
from src.metrics import calculate_advanced_metrics
from src.ratings import calculate_team_ratings
from src.train import expand_on_wl_cols
from sklearn.metrics import accuracy_score

import pandas as pd

from typing import List

def backtest():
    """Evaluate model performance on past end of season tournament games."""
    df = load_game_data("data/test_games.csv")
    df = preprocess_games(df)
    df = calculate_advanced_metrics(df)

    rating_metrics = ['TO_rate', 'ORB_rate', 'eFG%']
    for metric in rating_metrics:
        df = df.merge(calculate_team_ratings(df, metric), on='TeamID')

    X, y = df[[f"{metric}_rating" for metric in rating_metrics]], df['Win']
    model_data = load_model_data("models/basketball_model.pkl")
    model = model_data["model"]

    preds = model.predict(X)
    accuracy = accuracy_score(y, preds)
    print(f"Backtest Accuracy: {accuracy:.2f}")

def get_predicted_years() -> List[int]:
    predictions = pd.read_csv('stored_csvs/MAllPredictions.csv')
    predicted_years = predictions['Season'].unique()
    return (predicted_years)

def find_test_tourney_games() -> pd.DataFrame:
    years = get_predicted_years()

    m_ncaa_compact = load_game_data("kaggle_data/men/tournament/MNCAATourneyCompactResults.csv")
    m_secondary_compact = load_game_data("kaggle_data/men/tournament/MSecondaryTourneyCompactResults.csv")
    m_compact = pd.concat([m_ncaa_compact, m_secondary_compact], ignore_index=True)
    m_compact['Side'] = 'Men'

    m_compact = m_compact[m_compact['Season'].isin(years)].copy()
    m_compact = preprocess_games(m_compact)

    w_ncaa_compact = load_game_data("kaggle_data/women/tournament/WNCAATourneyCompactResults.csv")
    w_secondary_compact = load_game_data("kaggle_data/women/tournament/WSecondaryTourneyCompactResults.csv")
    w_compact = pd.concat([w_ncaa_compact, w_secondary_compact], ignore_index=True)
    w_compact['Side'] = 'Women'
    w_compact = w_compact[w_compact['Season'].isin(years)].copy()
    w_compact = preprocess_games(w_compact)

    return m_compact, w_compact



if __name__ == "__main__":
    m_test_tourney_games, w_test_tourney_games = find_test_tourney_games()
    all_test_tourney_games = pd.concat([m_test_tourney_games, w_test_tourney_games], ignore_index=True)
    all_test_tourney_games = expand_on_wl_cols(all_test_tourney_games)

    m_predictions = pd.read_csv("stored_csvs/MAllPredictions.csv")
    #print(m_predictions[(m_predictions['Season'] == 2025) & (m_predictions['TeamID'] == 1351) & (m_predictions['OppTeamID'] == 1350)].copy())
    w_predictions = pd.read_csv("stored_csvs/WAllPredictions.csv")
    all_predictions = pd.concat([m_predictions, w_predictions], ignore_index=True)

    #TODO figure out what we're doing here. We can try to merge in the oppid>id ones seperately, we can use the predict_home function, or we can save the backwards preds too
    all_test_tourney_games = all_test_tourney_games.merge(all_predictions, how = 'left', on = ['TeamID', 'OppTeamID', 'Loc', 'Side', 'Season'])
    all_test_tourney_games = all_test_tourney_games.merge(all_predictions, how='left', left_on=['TeamID', 'OppTeamID', 'Loc', 'Side', 'Season'])

    print(all_test_tourney_games[all_test_tourney_games.isna().any(axis=1)])
    #print(all_test_tourney_games)