def clean_data(df):

    df = df.copy()

    df = df.replace(-200, float("nan"))

    df = df.dropna(subset=["CO(GT)"])

    return df