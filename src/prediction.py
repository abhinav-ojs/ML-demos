import pandas as pd
import numpy as np

from split_data import features
from features import add_calendar_features

def predict_co(model, X_new):
    """
    Predict CO concentration using sensor measurements.

    Parameters
    ----------
    model : fitted sklearn model
        Trained regression pipeline.

    X_new : pandas DataFrame
        Must contain the 8 sensor features and a DatetimeIndex.

    Returns
    -------
    pandas Series
        Predicted CO concentrations in mg/m³.
    """

    # 1. Check input type
    if not isinstance(X_new, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # 2. Check for empty input
    if X_new.empty:
        raise ValueError("Input DataFrame is empty.")

    # 3. Check datetime index
    if not isinstance(X_new.index, pd.DatetimeIndex):
        raise TypeError("Input must have a DatetimeIndex.")

    if X_new.index.hasnans:
        raise ValueError("Datetime index contains missing timestamps.")

    # 4. Check required sensor columns
    missing_cols = [col for col in features if col not in X_new.columns]

    if missing_cols:
        raise ValueError(f"Missing required sensor columns: {missing_cols}")

    # 5. Select only the expected sensor columns
    X_input = X_new.loc[:, features].copy()

    # 6. Check data types
    non_numeric = [
        col for col in features
        if not pd.api.types.is_numeric_dtype(X_input[col])
    ]

    if non_numeric:
        raise TypeError(f"Non-numeric sensor columns: {non_numeric}")

    # 7. Reject infinite values
    if np.isinf(X_input.to_numpy()).any():
        raise ValueError("Input contains infinite values.")

    # 8. Generate calendar features
    X_input = add_calendar_features(X_input)

    # 9. Generate predictions
    predictions = model.predict(X_input)

    # 10. Return predictions with timestamps
    return pd.Series(
        predictions,
        name="predicted_CO_mg_m3",
        index=X_input.index
    )
