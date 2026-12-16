"""Run the 40 NIDS experiments using saved preprocessing and feature selection artifacts.
Derived from Notebook 06, Sections 6.1–6.8.
"""
import argparse
import time
from itertools import product

import gc
import json
import joblib
import psutil
import numpy as np
import pandas as pd

from pathlib import Path
from scipy import sparse

# Experimental settings
RANDOM_STATE = 42
TRAINING_SAMPLE_SIZE = 50_000
N_JOBS = 1

# Computational measurement settings
PREDICTION_REPEATS = 3
MEMORY_MONITOR_INTERVAL = 0.05
MIN_AVAILABLE_RAM_GIB = 1.5

# Dataset configuration
DATASETS = [
    "CICIDS2017",
    "UNSW-NB15"
]

FEATURE_METHODS = [
    "baseline",
    "chi_square",
    "rfe",
    "rf_importance"
]

ALGORITHMS = [
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "SVM",
    "KNN"
]


if __package__:
    from .models import save_model_configurations
    from .evaluation import evaluate_configuration
else:
    from models import save_model_configurations
    from evaluation import evaluate_configuration

ROOT = Path(__file__).resolve().parent.parent
TOTAL_CONFIGURATIONS = len(DATASETS) * len(FEATURE_METHODS) * len(ALGORITHMS)

def load_selections(FS_ROOT):
    # Load feature selection settings
    with open(FS_ROOT / "settings.json", "r") as file:
        fs_settings = json.load(file)

    assert fs_settings["random_state"] == RANDOM_STATE
    assert fs_settings["training_sample_size"] == TRAINING_SAMPLE_SIZE
    assert fs_settings["n_jobs"] == N_JOBS


    # Load saved training indices and feature subsets
    feature_selections = {}
    training_indices = {}

    for dataset in DATASETS:

        dataset_fs_dir = FS_ROOT / dataset

        training_indices[dataset] = np.load(
            dataset_fs_dir / "training_indices.npy"
        )

        feature_selections[dataset] = {
            method: np.load(
                dataset_fs_dir / f"{method}_indices.npy"
            )
            for method in FEATURE_METHODS
        }
    return training_indices, feature_selections

def load_dataset(dataset, DATA_ROOT, training_indices):

    dataset_dir = DATA_ROOT / dataset

    if dataset == "CICIDS2017":

        X_train = np.load(
            dataset_dir / "X_train_scaled.npy",
            mmap_mode="r"
        )

        X_test = np.load(
            dataset_dir / "X_test_scaled.npy",
            mmap_mode="r"
        )

        y_train = np.load(
            dataset_dir / "y_train.npy"
        )

        y_test = np.load(
            dataset_dir / "y_test.npy"
        )

        feature_names = joblib.load(
            dataset_dir / "feature_names.joblib"
        )

    elif dataset == "UNSW-NB15":

        X_train = sparse.load_npz(
            dataset_dir / "X_unsw_train.npz"
        ).tocsr()

        X_test = sparse.load_npz(
            dataset_dir / "X_unsw_test.npz"
        ).tocsr()

        y_train = np.load(
            dataset_dir / "y_unsw_train.npy"
        )

        y_test = np.load(
            dataset_dir / "y_unsw_test.npy"
        )

        feature_names = pd.read_csv(
            dataset_dir / "unsw_feature_names.csv"
        )["Feature Name"].tolist()

    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Reuse the exact training samples from Notebook 05
    indices = training_indices[dataset]

    X_train_sample = X_train[indices]
    y_train_sample = y_train.ravel()[indices]

    del X_train, y_train
    gc.collect()

    return (
        X_train_sample,
        X_test,
        y_train_sample,
        y_test.ravel(),
        feature_names
    )

def validate_data(DATA_ROOT, RESULTS_ROOT, training_indices, feature_selections):
    validation_results = []

    for dataset in DATASETS:

        print(f"Validating {dataset}...")

        X_train, X_test, y_train, y_test, feature_names = (
            load_dataset(dataset, DATA_ROOT, training_indices)
        )

        # Validate dataset dimensions
        assert X_train.shape[0] == len(y_train)
        assert X_test.shape[0] == len(y_test)
        assert X_train.shape[0] == TRAINING_SAMPLE_SIZE
        assert X_train.shape[1] == X_test.shape[1]
        assert X_train.shape[1] == len(feature_names)

        # Validate binary classification labels
        assert set(np.unique(y_train)) == {0, 1}
        assert set(np.unique(y_test)) == {0, 1}

        # Validate training sample indices
        indices = training_indices[dataset]

        assert len(indices) == TRAINING_SAMPLE_SIZE
        assert len(np.unique(indices)) == len(indices)
        assert np.all(indices >= 0)

        # Validate numerical values
        for X in [X_train, X_test]:

            if sparse.issparse(X):
                assert np.isfinite(X.data).all()

            else:
                for start in range(0, X.shape[0], 50_000):
                    assert np.isfinite(
                        X[start:start + 50_000]
                    ).all()

        # Validate feature selection indices
        n_features = X_train.shape[1]

        for method in FEATURE_METHODS:

            selected = feature_selections[dataset][method]

            assert selected.ndim == 1
            assert np.issubdtype(selected.dtype, np.integer)
            assert len(selected) > 0
            assert len(np.unique(selected)) == len(selected)
            assert np.all(selected >= 0)
            assert np.all(selected < n_features)

            if method == "baseline":
                assert np.array_equal(
                    np.sort(selected),
                    np.arange(n_features)
                )

            else:
                assert len(selected) == int(np.ceil(n_features / 2))

        # Record validation results
        validation_results.append({
            "Dataset": dataset,
            "Training Samples": X_train.shape[0],
            "Testing Samples": X_test.shape[0],
            "Total Features": n_features,
            "Training Benign": int(np.sum(y_train == 0)),
            "Training Attack": int(np.sum(y_train == 1)),
            "Testing Benign": int(np.sum(y_test == 0)),
            "Testing Attack": int(np.sum(y_test == 1)),
            "Validation": "Passed"
        })

        # Release memory
        del X_train, X_test, y_train, y_test, feature_names, X
        gc.collect()

        print(f"{dataset}: All validation checks passed.\n")


    validation_summary = pd.DataFrame(validation_results)

    print(validation_summary.to_string(index=False))

    validation_summary.to_csv(
        RESULTS_ROOT / "data_validation_summary.csv",
        index=False
    )

    print("All experimental datasets validated successfully.")
    return validation_summary

def run_dataset(dataset, DATA_ROOT, RESULTS_ROOT, training_indices, feature_selections):
    result_path = RESULTS_ROOT / f"{dataset}_results.csv"

    # Load previously completed results if available
    if result_path.exists():
        results = pd.read_csv(result_path).to_dict("records")
    else:
        results = []

    completed = {
        (r["algorithm"], r["feature_method"])
        for r in results
    }

    assert len(completed) == len(results), "Duplicate saved configurations"
    assert completed <= set(product(ALGORITHMS, FEATURE_METHODS)), "Unknown saved configuration"
    assert all(r["dataset"] == dataset for r in results), "Wrong dataset in saved results"

    total = len(ALGORITHMS) * len(FEATURE_METHODS)

    print(f"Dataset: {dataset}")
    print(f"Completed configurations: {len(completed)}/{total}")

    # Load experimental data
    X_train, X_test, y_train, y_test, feature_names = (
        load_dataset(dataset, DATA_ROOT, training_indices)
    )

    print(f"Training shape: {X_train.shape}")
    print(f"Testing shape: {X_test.shape}\n")

    experiment_start = time.perf_counter()

    try:

        for algorithm in ALGORITHMS:

            for feature_method in FEATURE_METHODS:

                configuration = (algorithm, feature_method)

                # Skip previously completed configurations
                if configuration in completed:
                    print(f"Skipping: {algorithm} | {feature_method}")
                    continue

                gc.collect()

                available_ram = (
                    psutil.virtual_memory().available / (1024 ** 3)
                )

                print(
                    f"[{len(completed) + 1}/{total}] "
                    f"{algorithm} | {feature_method}",
                    flush=True
                )

                print(
                    f"Available RAM: {available_ram:.3f} GiB",
                    flush=True
                )

                # Check available memory before execution
                if available_ram < MIN_AVAILABLE_RAM_GIB:
                    raise MemoryError(
                        "Insufficient available RAM. "
                        "Completed results have been preserved."
                    )

                configuration_start = time.perf_counter()

                # Train and evaluate configuration
                result = evaluate_configuration(
                    dataset,
                    algorithm,
                    feature_method,
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    feature_selections[dataset][feature_method]
                )

                # Save results immediately
                results.append(result)

                temp_path = result_path.with_suffix(".tmp")

                pd.DataFrame(results).to_csv(
                    temp_path,
                    index=False
                )

                temp_path.replace(result_path)

                completed.add(configuration)

                elapsed = (
                    time.perf_counter() - configuration_start
                )

                print(f"Accuracy: {result['accuracy']:.6f}")
                print(f"Precision: {result['precision']:.6f}")
                print(f"Recall: {result['recall']:.6f}")
                print(f"F1-score: {result['f1_score']:.6f}")
                print(f"FPR: {result['fpr']:.6f}")
                print(f"Training time: {result['training_time_s']:.4f} s")
                print(f"Detection time: {result['detection_time_ms']:.6f} ms/sample")
                print(f"Configuration runtime: {elapsed:.2f} s")
                print("Result saved.\n", flush=True)

    finally:

        # Release dataset memory
        del X_train, X_test, y_train, y_test, feature_names
        gc.collect()


    # Display experimental results
    cicids_results = pd.DataFrame(results)

    print(pd.DataFrame(results).to_string(index=False))

    total_elapsed = time.perf_counter() - experiment_start

    print(f"Completed configurations: {len(completed)}/{total}")
    print(f"Current session runtime: {total_elapsed / 60:.2f} minutes")
    print(f"Results saved to: {result_path}")

    assert len(completed) == total

    print(f"{dataset} evaluation completed successfully.")

def export_results(RESULTS_ROOT, validation_summary, feature_selections):
    cicids_results = pd.read_csv(
        RESULTS_ROOT / "CICIDS2017_results.csv"
    )

    unsw_results = pd.read_csv(
        RESULTS_ROOT / "UNSW-NB15_results.csv"
    )

    # Combine experimental results
    all_results = pd.concat(
        [cicids_results, unsw_results],
        ignore_index=True
    )

    # Validate experimental completeness
    expected_configurations = set(
        product(DATASETS, ALGORITHMS, FEATURE_METHODS)
    )

    actual_configurations = set(
        all_results[
            ["dataset", "algorithm", "feature_method"]
        ].itertuples(index=False, name=None)
    )

    assert len(all_results) == TOTAL_CONFIGURATIONS
    assert actual_configurations == expected_configurations

    assert not all_results.duplicated(
        subset=["dataset", "algorithm", "feature_method"]
    ).any()

    assert not all_results.isna().any().any()

    # Validate numerical values
    assert np.isfinite(
        all_results.select_dtypes(include=np.number)
    ).all().all()

    # Validate training sample sizes
    assert (
        all_results["training_samples"] == TRAINING_SAMPLE_SIZE
    ).all()

    # Validate testing sample sizes and feature counts
    for dataset in DATASETS:

        dataset_results = all_results[
            all_results["dataset"] == dataset
        ]

        expected_test_size = validation_summary.loc[
            validation_summary["Dataset"] == dataset,
            "Testing Samples"
        ].iloc[0]

        assert (
            dataset_results["testing_samples"] == expected_test_size
        ).all()

        for method in FEATURE_METHODS:

            method_results = dataset_results[
                dataset_results["feature_method"] == method
            ]

            expected_features = len(
                feature_selections[dataset][method]
            )

            assert (
                method_results["n_features"] == expected_features
            ).all()

    # Validate detection performance metrics
    performance_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "fpr"
    ]

    for metric in performance_metrics:
        assert all_results[metric].between(0, 1).all()

    # Validate confusion matrix counts
    tn = all_results["tn"]
    fp = all_results["fp"]
    fn = all_results["fn"]
    tp = all_results["tp"]

    assert (
        all_results[["tn", "fp", "fn", "tp"]] >= 0
    ).all().all()

    assert (
        tn + fp + fn + tp == all_results["testing_samples"]
    ).all()

    # Recalculate metrics from confusion matrices
    recalculated_metrics = {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": tp / (tp + fp).replace(0, np.nan),
        "recall": tp / (tp + fn).replace(0, np.nan),
        "f1_score": (2 * tp) / (2 * tp + fp + fn).replace(0, np.nan),
        "fpr": fp / (fp + tn).replace(0, np.nan)
    }

    for metric, values in recalculated_metrics.items():

        assert np.allclose(
            all_results[metric],
            values.fillna(0),
            rtol=1e-9,
            atol=1e-12
        ), f"Metric validation failed: {metric}"

    # Validate computational efficiency metrics
    assert (all_results["training_time_s"] > 0).all()
    assert (all_results["prediction_time_s"] > 0).all()
    assert (all_results["prediction_time_std_s"] >= 0).all()
    assert (all_results["detection_time_ms"] > 0).all()

    assert np.allclose(
        all_results["detection_time_ms"],
        all_results["prediction_time_s"]
        / all_results["testing_samples"] * 1000,
        rtol=1e-9,
        atol=1e-12
    )

    # Generate experimental completion summary
    completion_summary = (
        all_results.groupby("dataset")
        .agg(
            Configurations=("algorithm", "size"),
            Algorithms=("algorithm", "nunique"),
            Feature_Settings=("feature_method", "nunique"),
            Training_Samples=("training_samples", "first"),
            Testing_Samples=("testing_samples", "first")
        )
        .reset_index()
    )

    completion_summary["Status"] = "Completed"

    print(completion_summary.to_string(index=False))

    # Export consolidated experimental results
    all_results.to_csv(
        RESULTS_ROOT / "all_experimental_results.csv",
        index=False
    )

    completion_summary.to_csv(
        RESULTS_ROOT / "experiment_completion_summary.csv",
        index=False
    )

    # Display consolidated results


    print("All experimental validation checks passed.")
    print(f"Total completed configurations: {len(all_results)}")
    print(f"Missing values: {all_results.isna().sum().sum()}")
    print("Consolidated experimental results saved successfully.")
    print("Model training and evaluation completed successfully.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'datasets/processed_data')
    parser.add_argument('--feature-dir', type=Path, default=ROOT / 'results/feature_selection')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/model_evaluation')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_indices, feature_selections = load_selections(args.feature_dir)
    validation_summary = validate_data(args.data_dir, args.output_dir, training_indices, feature_selections)
    save_model_configurations(args.output_dir)
    for dataset in DATASETS:
        run_dataset(dataset, args.data_dir, args.output_dir, training_indices, feature_selections)
    export_results(args.output_dir, validation_summary, feature_selections)


if __name__ == '__main__':
    main()
