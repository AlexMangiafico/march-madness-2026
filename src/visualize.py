import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json

def display_simulated_probs(year, side, num_simulations):
    with open(f"simulated_tournaments/{side[0]}_{year}_{num_simulations}.json", "r") as file:
        slot_probabilities = json.load(file)

    filtered_probabilities = {
        key: value for key, value in slot_probabilities.items() if not key[-1] in {'a', 'b'}
    }

    formatted_probabilities = {
        (f"R0{key}" if not key.startswith("R") else key): value
        for key, value in filtered_probabilities.items()
    }

    probabilities = {
        "R1W1": {"Team A": 1.0},
        "R1W2": {"Team B": 1.0},
        "R1W3": {"Team C": 0.7, "Team D": 0.3},
        "R1W4": {"Team E": 1.0},
        "R2W1": {"Team A": 0.8, "Team C": 0.2},
        "R2W2": {"Team B": 0.6, "Team E": 0.4},
    }
    #print(probabilities)
    print(formatted_probabilities)

    data = []
    for slot, round_probs in formatted_probabilities.items():
        round_name = slot[:2]  # Extract round (e.g., "R1", "R2")
        for team, prob in round_probs.items():
            data.append([round_name, team, prob])  # Only add actual probabilities

    # Create DataFrame
    df = pd.DataFrame(data, columns=["Round", "Team", "Probability"])

    # Pivot the DataFrame
    df_pivot = df.pivot(index="Team", columns="Round", values="Probability").fillna(0)  # Fill missing values with 0

    rounds = sorted([col for col in df_pivot.columns if col.startswith("R")], reverse=True)  # Sort in descending order
    df_pivot = df_pivot.sort_values(by=rounds, ascending=False)

    # Plot heatmap
    plt.figure(figsize=(10, 6))
    sns.heatmap(df_pivot, annot=True, cmap="Blues", linewidths=0.5)
    plt.title("Probability of Advancing to Each Round in March Madness")
    plt.xlabel("Round")
    plt.ylabel("Team")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.show()