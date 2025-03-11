import pandas as pd

def load_game_data(filepath: str) -> pd.DataFrame:
    """Load raw season game data."""
    return pd.read_csv(filepath)

def preprocess_games(df: pd.DataFrame) -> pd.DataFrame:
    """Basic preprocessing for game data."""
    df = df.dropna()  # Handle missing values
    df['game_id'] = df.index  # Unique identifier for each game
    return df