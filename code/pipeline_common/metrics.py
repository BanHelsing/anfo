import math

from .manifest import VALID_LABELS


def regression_metrics(
    predictions_percent,
    targets_percent,
):
    predictions = [float(value) for value in predictions_percent]
    targets = [float(value) for value in targets_percent]
    if not predictions or len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have the same non-zero length.")
    errors = [prediction - target for prediction, target in zip(predictions, targets)]
    absolute_errors = [abs(error) for error in errors]
    count = len(errors)
    return {
        "mae_percent": sum(absolute_errors) / count,
        "rmse_percent": math.sqrt(sum(error * error for error in errors) / count),
        "mbe_percent": sum(errors) / count,
        "within_5_percent": 100.0 * sum(error <= 5.0 for error in absolute_errors) / count,
        "within_10_percent": 100.0 * sum(error <= 10.0 for error in absolute_errors) / count,
    }


def metrics_by_label(
    predictions_percent,
    targets_percent,
):
    result = {}
    for label in VALID_LABELS:
        pairs = [
            (prediction, target)
            for prediction, target in zip(predictions_percent, targets_percent)
            if round(target) == label
        ]
        if pairs:
            predictions, targets = zip(*pairs)
            result[label] = {
                "count": len(pairs),
                **regression_metrics(predictions, targets),
                "min_prediction_percent": min(predictions),
                "max_prediction_percent": max(predictions),
            }
    return result
