"""Detection and computational evaluation for NIDS.
Derived from Notebook 06, Sections 6.1 and 6.5.
"""

import time
import gc
import numpy as np

if __package__:
    from .models import create_model
else:
    from models import create_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Batch prediction setting
PREDICTION_BATCH_SIZE = 1000
PREDICTION_REPEATS = 3


# Calculate detection performance metrics
def calculate_detection_metrics(y_true, y_pred):
    """Calculate binary detection metrics with attack as the positive class."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# Perform memory-efficient batch prediction
def predict_in_batches(model, X_test, selected_indices):
    """Predict in batches and time only model.predict calls."""

    predictions = np.empty(
        X_test.shape[0],
        dtype=np.int8
    )

    total_prediction_time = 0.0

    for start in range(
        0, X_test.shape[0], PREDICTION_BATCH_SIZE
    ):

        end = min(
            start + PREDICTION_BATCH_SIZE,
            X_test.shape[0]
        )

        X_batch = X_test[start:end][:, selected_indices]

        start_time = time.perf_counter()

        batch_predictions = model.predict(X_batch)

        total_prediction_time += (
            time.perf_counter() - start_time
        )

        predictions[start:end] = batch_predictions

        del X_batch, batch_predictions

    return predictions, total_prediction_time


# Train and evaluate a single experimental configuration
def evaluate_configuration(
    dataset,
    algorithm,
    feature_method,
    X_train,
    X_test,
    y_train,
    y_test,
    selected_indices
):
    """Train and evaluate one configuration using supplied feature indices."""

    # Prepare selected training features
    X_train_selected = X_train[:, selected_indices]

    # Create an independent model
    model = create_model(algorithm)

    gc.collect()

    # Measure training time
    start_time = time.perf_counter()

    model.fit(X_train_selected, y_train)

    training_time = time.perf_counter() - start_time

    # Measure detection time
    prediction_times = []

    for repeat in range(PREDICTION_REPEATS):

        y_pred, prediction_time = predict_in_batches(
            model,
            X_test,
            selected_indices
        )

        prediction_times.append(prediction_time)

    mean_prediction_time = np.mean(prediction_times)

    # Average detection time per sample in milliseconds
    detection_time_ms = (
        mean_prediction_time / len(y_test)
    ) * 1000

    # Calculate detection performance
    metrics = calculate_detection_metrics(
        y_test,
        y_pred
    )

    # Record experimental results
    result = {
        "dataset": dataset,
        "algorithm": algorithm,
        "feature_method": feature_method,
        "n_features": len(selected_indices),
        "training_samples": len(y_train),
        "testing_samples": len(y_test),
        **metrics,
        "training_time_s": training_time,
        "prediction_time_s": mean_prediction_time,
        "prediction_time_std_s": np.std(prediction_times),
        "detection_time_ms": detection_time_ms
    }

    # Release memory
    del model, X_train_selected, y_pred
    gc.collect()

    return result
