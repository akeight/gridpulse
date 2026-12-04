import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def evaluate_forecast(y_true, y_pred):
    """
    Evaluate numerical demand forecasts.

    Both inputs should contain values in their
    original units (kW), not standardized values.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError("Actual and predicted shapes must match.")

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty predictions.")

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(y_pred).all()
    ):
        raise ValueError("Inputs contain NaN or infinite values.")

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    total_consumption = np.abs(y_true).sum()

    wape = (
        100 * np.abs(y_true - y_pred).sum()
        / total_consumption
        if total_consumption > 0
        else np.nan
    )

    bias = np.mean(y_pred - y_true)

    return {
        "MAE (kW)": mae,
        "RMSE (kW)": rmse,
        "R²": r2,
        "WAPE (%)": wape,
        "Bias (kW)": bias,
    }

def evaluate_peaks(y_true, y_pred, threshold):
    """
    Evaluate high-demand forecasting performance.

    threshold: Peak cutoff determined from TRAINING data.
    y_true and y_pred: Electricity demand in kW.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if y_true.shape != y_pred.shape or len(y_true) == 0:
        raise ValueError("Inputs must be nonempty and have matching shapes.")

    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Inputs must contain only finite values.")

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")

    actual_peaks = y_true >= threshold
    predicted_peaks = y_pred >= threshold

    tp = np.sum(actual_peaks & predicted_peaks)
    fp = np.sum(~actual_peaks & predicted_peaks)
    fn = np.sum(actual_peaks & ~predicted_peaks)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    peak_errors = y_pred[actual_peaks] - y_true[actual_peaks]

    return {
        "Peak Count": int(actual_peaks.sum()),
        "Peak MAE (kW)": (
            float(np.mean(np.abs(peak_errors)))
            if len(peak_errors) else np.nan
        ),
        "Peak Precision": float(precision),
        "Peak Recall": float(recall),
        "Peak F1": float(f1),
        "Peak Underprediction (%)": (
            float(100 * np.mean(peak_errors < 0))
            if len(peak_errors) else np.nan
        ),
    }