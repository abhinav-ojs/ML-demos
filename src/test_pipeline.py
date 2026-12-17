import pandas as pd
import matplotlib.pyplot as plt

from data_loader import load_data
from preprocessing import clean_data
from features import create_time_features
from split_data import split_data
from features import add_calendar_features
from baseline import run_baseline, calculate_metrics
from model_training import train_models
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from model_tuning import tune_random_forest
from model_evaluation import evaluate_final_model
from model_saving import save_model, load_model
from prediction import predict_co

# Step 1: Load data
raw_df = load_data()

# Step 2: Clean data
cleaned_df = clean_data(raw_df)

# Step 3: Prepare timestamp
timestamp_df = create_time_features(cleaned_df)

# Step 4: Split into training and testing sets
X_train, X_test, Y_train, Y_test = split_data(timestamp_df)

# Enhanced datasets: 11 features
X_train_cal = add_calendar_features(X_train)
X_test_cal = add_calendar_features(X_test)

# Display results
print("Raw data:", raw_df.shape)
print("Cleaned data:", cleaned_df.shape)


print("\nTraining features:", X_train.shape)
print("Training target:", Y_train.shape)

print("\nTesting features:", X_test.shape)
print("Testing target:", Y_test.shape)

print("\nTraining period:")
print(X_train.index.min(), "to", X_train.index.max())

print("\nTesting period:")
print(X_test.index.min(), "to", X_test.index.max())

print("\nTraining feature columns:")
print(X_train.columns.tolist())

print("\nTesting feature columns:")
print(X_test.columns.tolist())

baseline_results = run_baseline(
    X_train,
    Y_train,
    X_test,
    Y_test
)

print("\nBaseline results:")
print(baseline_results.round(3))

# Train models using the original 8 features
models, predictions, model_results = train_models(
    X_train,
    Y_train,
    X_test,
    Y_test
)

# Convert results into a DataFrame
model_results_df = pd.DataFrame(model_results).T

# Compare baseline and ML models
all_results = pd.concat([
    baseline_results,
    model_results_df
])

print("\nInitial Model comparison:")
print(all_results.round(3))

# Calculate prediction errors (observed - predicted)
linear_residuals = Y_test - predictions["Linear regression"]
forest_residuals = Y_test - predictions["Random forest (200 trees)"]

# Plot actual vs predicted values
plt.figure(figsize=(7, 5))

plt.scatter(
    Y_test,
    predictions["Linear regression"],
    alpha=0.4,
    label="Linear Regression"
)

plt.scatter(
    Y_test,
    predictions["Random forest (200 trees)"],
    alpha=0.4,
    label="Random Forest"
)

# Ideal prediction line
plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()],
    linestyle="--",
    color="black"
)

plt.xlabel("Actual CO concentration")
plt.ylabel("Predicted CO concentration")
plt.title("Actual vs Predicted CO")
plt.legend()
plt.show()

# Residuals
linear_residuals.resample("D").mean().plot(
    figsize=(12, 3.5),
    title="Linear Regression: Daily Mean Residual"
)

plt.axhline(0, color="black", linestyle="--")
plt.ylabel("Observed - predicted (mg/m³)")
plt.show()

# Different feature combinations to test

feature_sets = {

    "All features": list(X_train.columns),

    "S2 only": ["PT08.S2(NMHC)"],

    "S1 only": ["PT08.S1(CO)"],

    "S1 + S5 (no S2)": [
        "PT08.S1(CO)",
        "PT08.S5(O3)"
    ],

    "S1 + S2 + S5": [
        "PT08.S1(CO)",
        "PT08.S2(NMHC)",
        "PT08.S5(O3)"
    ],

    "Weather only": ["T", "RH", "AH"],

    "All sensors, no weather": [
        "PT08.S1(CO)",
        "PT08.S2(NMHC)",
        "PT08.S3(NOx)",
        "PT08.S4(NO2)",
        "PT08.S5(O3)"
    ]
}


# Store results
ablation_results = {}

for experiment, columns in feature_sets.items():

    model = models["Linear regression"]

    model.fit(X_train[columns], Y_train)

    predicted = model.predict(X_test[columns])

    ablation_results[experiment] = calculate_metrics(
        Y_test,
        predicted
    )


# Display comparison
ablation_df = pd.DataFrame(ablation_results).T

print("\nFeature ablation results:")
print(ablation_df.round(3))

# Extract the Random Forest from its pipeline
fitted_random_forest = models[
    "Random forest (200 trees)"
].named_steps["randomforestregressor"]

# Get feature importance values
feature_importance = pd.Series(
    fitted_random_forest.feature_importances_,
    index=X_train.columns,
    name="importance"
).sort_values(ascending=False)

# Display values
print("\nRandom Forest Feature Importance:")
print(feature_importance.round(4))

# Plot feature importance
ax = feature_importance.sort_values().plot(
    kind="barh",
    figsize=(8, 5)
)

ax.set_title("Random Forest Feature Importance")
ax.set_xlabel("Importance")

plt.tight_layout()
plt.show()

# Time-series cross-validation
tscv = TimeSeriesSplit(n_splits=5)

fold_r2 = {}

# Compare Linear Regression and Random Forest
for name in [
    "Linear regression",
    "Random forest (200 trees)"
]:

    scores = cross_validate(
        models[name],
        X_train,
        Y_train,
        cv=tscv,
        scoring="r2"
    )

    fold_r2[name] = scores["test_score"]


# Create comparison table
fold_table = pd.DataFrame(
    fold_r2,
    index=[f"Fold {i}" for i in range(1, 6)]
)

fold_table.loc["Mean"] = fold_table.mean()

print("\nTime-series cross-validation results:")
print(fold_table.round(3))

# Calendar feature comparison

X_train_cal = add_calendar_features(X_train)

calendar_cv_results = {}

for name in [
    "Linear regression",
    "Random forest (200 trees)"
]:

    # Original 8-feature cross-validation
    original_scores = cross_validate(
        models[name],
        X_train,
        Y_train,
        cv=tscv,
        scoring="r2"
    )

    # 11-feature cross-validation
    calendar_scores = cross_validate(
        models[name],
        X_train_cal,
        Y_train,
        cv=tscv,
        scoring="r2"
    )

    calendar_cv_results[name] = {
        "Original features": original_scores["test_score"].mean(),
        "With calendar features": calendar_scores["test_score"].mean()
    }


calendar_comparison = pd.DataFrame(calendar_cv_results).T

print("\nCalendar feature comparison:")
print(calendar_comparison.round(3))


# Hyperparameter tuning

search, tuning_results = tune_random_forest(
    models["Random forest (200 trees)"],
    X_train_cal,
    Y_train,
    tscv
)

print("\nHyperparameter tuning results:")
print(tuning_results.round(3).to_string(index=False))

print("\nBest settings:")
print(search.best_params_)

print("\nBest cross-validation R2:")
print(round(search.best_score_, 3))

# Select the best fitted model
final_model = search.best_estimator_

# Evaluate on chronological test data
final_metrics, prediction_results = evaluate_final_model(
    final_model,
    X_test,
    Y_test
)

# Add final model to existing comparison
final_results = pd.concat([
    all_results,
    pd.DataFrame(
        {"Random Forest Tuned": final_metrics}
    ).T
])

print("\nFinal model comparison:")
print(final_results.round(3))

print("\nFirst three predictions:")
print(prediction_results.head(3))

# Save the final trained model
model_path = save_model(final_model)

# Load the saved model
loaded_model = load_model(model_path)

# Test the prediction function with three rows
sample_input = X_test.head(3)

sample_predictions = predict_co(loaded_model, sample_input)

print("\nSample predictions:")
print(sample_predictions)

# Final Comparison
comparison = pd.DataFrame({
    "Actual_CO": Y_test.loc[sample_input.index],
    "Predicted_CO": sample_predictions
})

comparison["Error"] = (
    comparison["Actual_CO"] - comparison["Predicted_CO"]
)

print(comparison.round(3))