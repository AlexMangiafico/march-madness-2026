import pandas as pd
import json
from src.predict import append_predictions_to_matchups
import numpy as np
from collections import defaultdict



def get_seeds_slots(year, side):
    if side == 'Men':
        seeds = pd.read_csv('kaggle_data/men/tournament/MNCAATourneySeeds.csv')
        slots = pd.read_csv('kaggle_data/men/tournament/MNCAATourneySlots.csv')
    elif side == 'Women':
        seeds = pd.read_csv('kaggle_data/women/tournament/WNCAATourneySeeds.csv')
        slots = pd.read_csv('kaggle_data/women/tournament/WNCAATourneySlots.csv')

    return seeds[seeds['Season'] == year].copy(), slots[slots['Season'] == year].copy()

def convert_to_probabilities(count_dict):
    prob_dict = {}
    for key, value_counts in count_dict.items():
        total = sum(value_counts.values())  # Total occurrences for this key
        prob_dict[key] = {val: count / total for val, count in value_counts.items()}
    return prob_dict

def simulate_single_tourney(seeds, slots):
    decided =  seeds.set_index('Seed')['TeamID'].to_dict()
    undecided = slots.copy()

    while len(undecided) > 0:
        undecided['TeamID'] = undecided['StrongSeed'].map(decided)
        undecided['OppTeamID'] = undecided['WeakSeed'].map(decided)

        undecided = append_predictions_to_matchups(undecided, 'lr')
        undecided['SimulatedWinner'] = np.where(np.random.rand(len(undecided)) < undecided['Pred'], undecided['TeamID'], undecided['OppTeamID'])
        newly_decided = undecided.copy().dropna()
        decided.update(newly_decided.set_index('Slot')['SimulatedWinner'].astype(int).to_dict())
        undecided = undecided[undecided.isna().any(axis=1)].copy()
        undecided = undecided[undecided.columns.intersection(slots.columns)]
    # print(decided)
    return decided

def simulate_bracket(year, side, num_simulations):
    seeds, slots = get_seeds_slots(year, side)
    slots['Loc'] = 0
    slots['Side'] = side
    compiled_simulated_results = defaultdict(lambda: defaultdict(int))
    for _ in range(num_simulations):
        new_simulated_results = simulate_single_tourney(seeds, slots)
        for key, value in new_simulated_results.items():
            compiled_simulated_results[key][value] += 1  # Increment count for value occurrence

    advancement_probs = convert_to_probabilities(compiled_simulated_results)
    print(advancement_probs)
    with open(f"simulated_tournaments/{side[0]}_{year}_{num_simulations}.json", "w") as file:
        json.dump(advancement_probs, file)

    #return advancement_probs

if __name__ == "__main__":
    year = 2024
    side = 'Men'
    num_simulations = 3
    simulate_bracket(year, side, num_simulations)
    # for key, probs in advancement_probs.items():
    #     print(f"{key}: {dict(probs)}")


