
import pandas as pd
from pathlib import Path


def load_data():

    project_folder = Path(__file__).resolve().parent.parent

    data_path = (
        project_folder
        / "data"
        / "air_quality"
        / "raw"
        / "AirQualityUCI.csv"
    )

    df = pd.read_csv(data_path, sep=";", decimal=",")

    df = df.dropna(axis=0, how="all")
    df = df.dropna(axis=1, how="all")

    return df