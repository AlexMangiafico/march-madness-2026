import src.train, src.predict, src.oddstrader_comparison, src.backtest, src.ratings, src.simulate, src.visualize


if __name__ == "__main__":
    #TODO General ideas: include other features like coach experience, conference stats

    #Define params
    rating_metrics = ['Score', 'Possessions', 'FGPercent', 'FG3Percent', 'Att3Percent', 'FTPercent', 'ORPercent',
                      'AstPercent', 'PointsPerPoss', 'TOPerPoss', 'StlPerPoss', 'BlkPerPoss', 'PFPerPoss']
    begin_train_year = 2021
    start_predict = 2021
    end_predict = 2025


    #Produce Rating csvs (second line takes ~12 minutes because it goes back to 1985 for men just in case)
    #training_games = src.train.get_training_games_stats()
    #src.ratings.build_rating_features(training_games, rating_metrics)


    #Train models
    #training_matchups = training_games[['Season', 'Side', 'TeamID', 'OppTeamID', 'Loc', 'OppLoc', 'Win']].copy()
    #training_matchups = training_matchups[training_matchups['Season'] >= begin_train_year]
    #matchups_features = src.train.add_rating_features_to_matchups(training_matchups, rating_metrics)
    #src.train.train_models(matchups_features, ['lr', 'rf', 'nn'])

    #src.predict.predict_all_possible_matchups(start_predict, end_predict, rating_metrics)
    src.oddstrader_comparison.main()
    #src.backtest.backtest_predicted_years(['lr', 'rf', 'nn'])

    year = 2025
    side = 'Men'
    #num_simulations = 3
    #src.simulate.simulate_proba(year, side, 'lr')
    #src.visualize.advancement_heatmap(year, side, 'lr')
    #src.visualize.tree_diagram(year, side, 'lr')

