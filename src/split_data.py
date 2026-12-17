
# Features used by the model
features = [
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH"
]

# Target we want to predict
target = "CO(GT)"


def split_data(df):

    # Remove rows where all eight input features are missing
    fully_empty_rows = df[features].isna().all(axis=1)
    df = df[~fully_empty_rows].copy()

    # Separate input features and target
    X = df[features].copy()
    Y = df[target].copy()

    # Determine the 80% split position
    split_position = int(len(X) * 0.80)

    # First 80%: training data
    X_train = X.iloc[:split_position].copy()
    Y_train = Y.iloc[:split_position].copy()

    # Last 20%: testing data
    X_test = X.iloc[split_position:].copy()
    Y_test = Y.iloc[split_position:].copy()

    return X_train, X_test, Y_train, Y_test
