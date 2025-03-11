# Function to calculate the offensive and defensive rating adjustments
def adjust_ratings(games_expanded, creation_ratings, prevention_ratings, metric, metric_average, iterations=1, k=.01):
    for _ in range(iterations):
        #print(defensive_ratings[1101])
        #TODO weight late season games more heavily here maybe? Like include those rows more times?
        #Manual injury updates?
        #TODO can also probably produce error metrics here to generate distributions for each of these stats where we could do monte carlo to simulate a game enough to know the winner
        #TODO some way of tracking if we've iterated enough for things to stabilize, some kind of max adj, probably just save the whole frame as prev or something
        for _, game in games_expanded.iterrows():
            team = game['TeamID']
            opponent = game['OppTeamID']

            # Calculate expected value of metric for both teams
            #team's expected points is a combination of how good they are at creating points and how bad the opponent is at preventing points
            expected_team_creation = creation_ratings[team] * (prevention_ratings[opponent] / metric_average)
            expected_opponent_creation = creation_ratings[opponent] * (prevention_ratings[team] / metric_average)

            actual_team_metric = game[metric]
            actual_opponent_metric = game['Opp' + metric]

            team_rating_adjustment = 0
            opponent_rating_adjustment = 0

            if actual_team_metric is not None:
                team_rating_adjustment = k * (actual_team_metric - expected_team_creation)
            if actual_opponent_metric is not None:
                opponent_rating_adjustment = k * (actual_opponent_metric - expected_opponent_creation)

            creation_ratings[team] += team_rating_adjustment
            prevention_ratings[team] += opponent_rating_adjustment
            creation_ratings[opponent] += opponent_rating_adjustment
            prevention_ratings[opponent] += team_rating_adjustment

    return creation_ratings, prevention_ratings