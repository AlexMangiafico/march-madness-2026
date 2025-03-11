from src.model import load_model
from src.data_loader import load_game_data, preprocess_games
from src.metrics import calculate_advanced_metrics
from src.ratings import calculate_team_ratings

import pandas as pd
from itertools import combinations, permutations
from typing import List

def predict_future_games():
    """Predict outcomes of future games using trained model."""
    df = load_game_data("data/future_games.csv")
    df = preprocess_games(df)
    df = calculate_advanced_metrics(df)

    rating_metrics = ['TO_rate', 'ORB_rate', 'eFG%']
    for metric in rating_metrics:
        df = df.merge(calculate_team_ratings(df, metric), on='TeamID')

    X_future = df[[f"{metric}_rating" for metric in rating_metrics]]
    model = load_model("models/basketball_model.pkl")
    predictions = model.predict(X_future)

    df['predicted_win'] = predictions
    df.to_csv("data/predictions.csv", index=False)


def side_year_possible_matchups(teams, year):
    team_list = teams[(teams['LastD1Season'] >= year) & (teams['FirstD1Season'] <= year)]['TeamID'].tolist()
    unique_combos = list(combinations(team_list, 2))
    no_loc_matchups = pd.DataFrame(unique_combos, columns=['TeamID', 'OppTeamID'])
    no_loc_matchups['Season'] = year
    matchups_by_loc = []
    for loc in [-1,0,1]:
        loc_matchups = no_loc_matchups.copy()
        loc_matchups['Loc'] = loc
        matchups_by_loc.append(loc_matchups)

    all_possible_matchups = pd.concat(matchups_by_loc, ignore_index=True)
    return all_possible_matchups

def create_all_possible_matchups(years: range):
    m_all_teams = pd.read_csv('data/men/MTeams.csv')
    w_all_teams = pd.read_csv('data/women/WTeams.csv')

    # These columns aren't provided, I guess we're supposed to assume the schools have been the same?????
    w_all_teams['FirstD1Season'] = 2000
    w_all_teams['LastD1Season'] = 2025

    m_matchups_by_year = []
    w_matchups_by_year = []

    for year in years:
        m_matchups_by_year.append(side_year_possible_matchups(m_all_teams, year))
        w_matchups_by_year.append(side_year_possible_matchups(w_all_teams, year))

    m_all_possible_matchups = pd.concat(m_matchups_by_year, ignore_index=True)
    w_all_possible_matchups = pd.concat(w_matchups_by_year, ignore_index=True)
    m_all_possible_matchups['Side'] = 'Men'
    w_all_possible_matchups['Side'] = 'Women'

    return m_all_possible_matchups, w_all_possible_matchups

if __name__ == "__main__":
    print("asdf")
    start_predict = 2021
    end_predict = 2025
    years_to_predict = range(start_predict, end_predict + 1)

    m_matchups, w_matchups = create_all_possible_matchups(years_to_predict)
    print(m_matchups)
    #predict_future_games()