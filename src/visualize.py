import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json



def advancement_heatmap(year, side, model_type):
    formatted_probabilities = get_advancement_dict(year, side, model_type)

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
    plt.figure(figsize=(12, 14))
    sns.heatmap(df_pivot, annot=True, cmap="Blues", linewidths=0.5)

    # Set the title and labels
    plt.title("Probability of Advancing to Each Round in March Madness")
    plt.xlabel("Round")
    plt.ylabel("Team")

    # Rotate the x-ticks and y-ticks to avoid overlapping
    plt.xticks(rotation=45, ha='right')  # Rotate x-axis labels
    plt.yticks(rotation=0, ha='right')  # Ensure y-axis labels are readable

    # To show all the team names, adjust the tick parameters
    plt.tight_layout()  # Ensures there's enough space to show labels

    # Show the plot
    plt.show()

def get_advancement_dict(year, side, model_type):
    with open(f"simulated_tournaments/{side[0]}_{year}_{model_type}_proba.json", "r") as file:
        slot_probabilities = json.load(file)


    filtered_probabilities = {
        key: value for key, value in slot_probabilities.items() if not key[-1] in {'a', 'b'}
    }

    formatted_probabilities = {
        (f"R0{key}" if not key.startswith("R") else key): value
        for key, value in filtered_probabilities.items()
    }
    return formatted_probabilities

def tree_diagram(year, side, model_type):
    probs = get_advancement_dict(year, side, model_type)
    print(probs)