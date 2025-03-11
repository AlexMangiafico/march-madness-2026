from sklearn.ensemble import RandomForestClassifier
import joblib

def get_model():
    """Initialize and return a model."""
    return RandomForestClassifier(n_estimators=100, random_state=42)

def save_model(model, path: str):
    """Save trained model to a file."""
    joblib.dump(model, path)

def load_model(path: str):
    """Load model from file."""
    return joblib.load(path)