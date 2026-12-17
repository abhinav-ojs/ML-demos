
import joblib
from pathlib import Path


def save_model(model):

    project_folder = Path(__file__).resolve().parent.parent

    model_folder = project_folder / "models"
    model_folder.mkdir(parents=True, exist_ok=True)

    model_path = model_folder / "co_random_forest.joblib"

    joblib.dump(model, model_path)

    print("Model saved at:", model_path)

    return model_path


def load_model(model_path):

    model = joblib.load(model_path)

    print("Model loaded successfully.")

    return model
