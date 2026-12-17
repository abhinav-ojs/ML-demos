
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5
    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


def run_baseline(X_train, Y_train, X_test, Y_test):

    results = {}

    # Try both mean and median strategies
    for strategy in ("mean", "median"):

        model = DummyRegressor(strategy=strategy)

        # Learn the baseline from training data
        model.fit(X_train, Y_train)

        # Predict on test data
        predictions = model.predict(X_test)

        # Calculate performance
        results[f"Dummy ({strategy})"] = calculate_metrics(
            Y_test,
            predictions
        )

    return pd.DataFrame(results).T
