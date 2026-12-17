
import pandas as pd
from sklearn.model_selection import GridSearchCV


def tune_random_forest(model, X_train, Y_train, tscv):

    # Parameters to test
    param_grid = {
        "randomforestregressor__min_samples_leaf": [1, 3, 10],
        "randomforestregressor__max_features": [0.33, 0.66, 1.0]
    }

    # Set up the search
    search = GridSearchCV(
        model,
        param_grid,
        cv=tscv,
        scoring="r2"
    )

    # Run the search using training data only
    search.fit(X_train, Y_train)

    # Collect the results
    results = pd.DataFrame(search.cv_results_)

    results = results[[
        "param_randomforestregressor__min_samples_leaf",
        "param_randomforestregressor__max_features",
        "mean_test_score",
        "std_test_score"
    ]]

    results = results.sort_values(
        "mean_test_score",
        ascending=False
    )

    return search, results
