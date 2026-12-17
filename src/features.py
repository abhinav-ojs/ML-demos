
import pandas as pd
import numpy as np


def create_time_features(df):

    df = df.copy()

    # Convert Date and Time into datetime
    timestamp = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H.%M.%S",
        errors="raise"
    )

    # Remove original Date and Time columns
    df = df.drop(columns=["Date", "Time"])

    # Set timestamp as index
    df.index = timestamp
    df.index.name = "Timestamp"

    # Sort observations chronologically
    df = df.sort_index()

    return df


def add_calendar_features(df):

    df = df.copy()

    hour = df.index.hour

    # Cyclical encoding of hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Weekend indicator
    df["is_weekend"] = (
        df.index.day_of_week >= 5
    ).astype(int)

    return df
