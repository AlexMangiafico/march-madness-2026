import pandas as pd

def load_game_data(filepath: str) -> pd.DataFrame:
    """Load raw season game data."""
    return pd.read_csv(filepath)

def preprocess_games(df: pd.DataFrame) -> pd.DataFrame:
    """Basic preprocessing for game data."""
    df = df.dropna()  # Handle missing values
    df['game_id'] = df.index  # Unique identifier for each game
    return df

def load_all_detailed_results() -> pd.DataFrame:
    m_detailed_results = load_game_data('data/men/MRegularSeasonDetailedResults.csv')
    m_detailed_results['Side'] = 'Men'
    w_detailed_results = load_game_data('data/women/WRegularSeasonDetailedResults.csv')
    w_detailed_results['Side'] = 'Women'

    detailed_results = pd.concat([m_detailed_results, w_detailed_results], ignore_index=True)

    return detailed_results