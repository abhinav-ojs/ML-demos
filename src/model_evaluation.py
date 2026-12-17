
import pandas as pd

from baseline import calculate_metrics
from features import add_calendar_features


def evaluate_final_model(model, X_test, Y_test):

    # Add calendar features to the test data
    X_test_cal = add_calendar_features(X_test)

    # Generate predictions
    predictions = model.predict(X_test_cal)

    # Calculate evaluation metrics
    metrics = calculate_metrics(Y_test, predictions)

    # Create a table of actual and predicted values
    prediction_results = pd.DataFrame({
        "Actual_CO": Y_test,
        "Predicted_CO": predictions
    }, index=Y_test.index)

    prediction_results["Error"] = (
        prediction_results["Actual_CO"]
        - prediction_results["Predicted_CO"]
    )

    return metrics, prediction_results
