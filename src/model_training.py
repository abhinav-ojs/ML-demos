
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from baseline import calculate_metrics

RANDOM_STATE = 42


def train_models(X_train, Y_train, X_test, Y_test):

    # Define the three models
    model_pipelines = {

        "Linear regression": make_pipeline(
            SimpleImputer(strategy="median"),
            LinearRegression()
        ),

        "Decision tree (depth 6)": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeRegressor(
                max_depth=6,
                random_state=RANDOM_STATE
            )
        ),

        "Random forest (200 trees)": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=1
            )
        )
    }

    predictions = {}
    results = {}

    # Train and evaluate each model
    for model_name, model in model_pipelines.items():

        model.fit(X_train, Y_train)

        predicted_values = model.predict(X_test)

        predictions[model_name] = predicted_values

        results[model_name] = calculate_metrics(
            Y_test,
            predicted_values
        )

    return model_pipelines, predictions, results
