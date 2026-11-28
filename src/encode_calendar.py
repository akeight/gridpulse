import numpy as np

def encode_calendar(X):
    X = X.copy()

    # Cyclical encoding for day of week and month
    for col, period in [
        ("day_of_week", 7),
        ("month", 12),
    ]:
        angle = 2 * np.pi * X[col] / period

        X[f"{col}_sin"] = np.sin(angle)
        X[f"{col}_cos"] = np.cos(angle)

    # One-hot encoding for hour of day
    for hour in range(24):
        X[f"hour_{hour}"] = (
            X["hour"] == hour
        ).astype(int)

        # Hour and weekend interaction
        X[f"hour_{hour}_weekend"] = (
            X[f"hour_{hour}"] * X["is_weekend"]
        )

    return X.drop(
        columns=["hour", "day_of_week", "month"]
    )