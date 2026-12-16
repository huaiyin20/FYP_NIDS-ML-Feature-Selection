"""Feature selection module for NIDS comparative evaluation.
Reproduces the feature subsets and training sample indices from Notebook 05.
"""

import argparse
import os
import gc
import json
import psutil
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy import sparse
from sklearn.feature_selection import chi2, RFE
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from threading import Thread, Event
from time import perf_counter
from threadpoolctl import threadpool_limits

RANDOM_STATE = 42
N_JOBS = 1
RF_N_ESTIMATORS = 100
KEEP_RATIO = 0.5
RFE_STEP = 0.1
MIN_AVAILABLE_RAM_GIB = 1.5
SOFT_RUNTIME_LIMIT_SECONDS = 300
MEMORY_MONITOR_INTERVAL = 0.05
BYTES_PER_MIB = 1024 ** 2
BYTES_PER_GIB = 1024 ** 3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT = PROJECT_ROOT / "datasets" / "processed_data"
OUT = PROJECT_ROOT / "results" / "feature_selection"
DATASETS = ["CICIDS2017", "UNSW-NB15"]

# Common training budget used in Notebooks 05 and 06.
TRAINING_SAMPLE_SIZE = 50_000

## 5.2 Load Preprocessed Training Data

def load_training(dataset, data_dir=ROOT):
    """Load and validate preprocessed training features and labels."""
    p = Path(data_dir) / dataset
    
    if dataset == 'CICIDS2017':
        X = np.load(p / 'X_train_scaled.npy', mmap_mode='r')
        raw = np.load(p / 'X_train.npy', mmap_mode='r')
        y = np.load(p / 'y_train.npy')
        names = joblib.load(p / 'feature_names.joblib')
        n_num = len(names)
        
    elif dataset == "UNSW-NB15":
        X = sparse.load_npz(p / 'X_unsw_train.npz').tocsr()
        raw = np.load(p / 'X_unsw_train_num_raw.npy', mmap_mode='r')
        y = np.load(p / 'y_unsw_train.npy')
        meta = pd.read_csv(p / 'unsw_feature_names.csv')
        assert np.array_equal(meta['Feature Index'], np.arange(len(meta)))
        names = meta['Feature Name'].tolist()
        n_num = raw.shape[1]
        assert (meta['Feature Type'].iloc[:n_num] == 'Numerical').all()
        assert (meta['Feature Type'].iloc[n_num:] == 'One-Hot Encoded').all()
    
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    y = y.ravel()
    assert X.shape == (len(y), len(names))
    assert raw.shape == (len(y), n_num)
    assert len(set(names)) == len(names)
    assert set(np.unique(y)) == {0, 1}
    return X, raw, y, names, n_num

## 5.3 Computational Measurement Functions

# Define process memory monitoring class
class MemoryMonitor:

    def __init__(
        self,
        interval=MEMORY_MONITOR_INTERVAL
    ):

        self.interval = interval

        self.process = psutil.Process(os.getpid())

        self.stop_event = Event()

        self.thread = None

        self.baseline_rss = 0
        self.peak_rss = 0

        self.baseline_available_ram = 0
        self.min_available_ram = 0

        self.sample_count = 0

    # Record current memory measurements
    def sample_memory(self):

        current_rss = (
            self.process.memory_info().rss
        )

        available_ram = (
            psutil.virtual_memory().available
        )

        self.peak_rss = max(
            self.peak_rss,
            current_rss
        )

        self.min_available_ram = min(
            self.min_available_ram,
            available_ram
        )

        self.sample_count += 1

    # Continuously monitor memory
    def monitor_memory(self):

        while not self.stop_event.wait(
            self.interval
        ):

            self.sample_memory()

    # Start memory monitoring
    def start(self):

        self.stop_event.clear()

        self.baseline_rss = (
            self.process.memory_info().rss
        )

        self.peak_rss = self.baseline_rss

        self.baseline_available_ram = (
            psutil.virtual_memory().available
        )

        self.min_available_ram = (
            self.baseline_available_ram
        )

        self.sample_count = 1

        self.thread = Thread(
            target=self.monitor_memory,
            daemon=True
        )

        self.thread.start()

    # Stop memory monitoring
    def stop(self):

        self.stop_event.set()

        if self.thread is not None:

            self.thread.join()

        # Record final memory measurement
        self.sample_memory()

    # Return memory monitoring results
    def get_results(self):

        return {
            "Baseline Memory (MiB)": (
                self.baseline_rss
                / BYTES_PER_MIB
            ),

            "Observed Peak Memory (MiB)": (
                self.peak_rss
                / BYTES_PER_MIB
            ),

            "Additional Memory (MiB)": (
                self.peak_rss
                - self.baseline_rss
            ) / BYTES_PER_MIB,

            "Baseline Available RAM (GiB)": (
                self.baseline_available_ram
                / BYTES_PER_GIB
            ),

            "Minimum Available RAM (GiB)": (
                self.min_available_ram
                / BYTES_PER_GIB
            ),

            "Memory Samples": self.sample_count
        }




# Measure execution time and process memory
def measure_operation(
    operation,
    *args,
    **kwargs
):

    monitor = MemoryMonitor()

    monitor.start()

    try:

        start_time = perf_counter()

        try:

            result = operation(
                *args,
                **kwargs
            )

        finally:

            elapsed_time = (
                perf_counter() - start_time
            )

    finally:

        monitor.stop()

    measurements = {
        "Execution Time (s)": elapsed_time
    }

    measurements.update(
        monitor.get_results()
    )

    return result, measurements




# Check available computational resources
def check_available_memory(
    minimum_ram_gib=MIN_AVAILABLE_RAM_GIB
):

    available_ram_gib = (
        psutil.virtual_memory().available
        / BYTES_PER_GIB
    )

    sufficient_memory = (
        available_ram_gib >= minimum_ram_gib
    )

    return (
        sufficient_memory,
        available_ram_gib
    )


print("Resource checking function defined.")

## 5.4 Feature Selection Methods

# Chi-square requires non-negative input; scaling is used for scoring only.
def chi_scores(X, raw, y, n_num):
    """Compute Chi-square scores using non-negative training features."""
    numerical = MinMaxScaler().fit_transform(raw)
    numerical = np.maximum(numerical, 0)
    scores = chi2(numerical, y)[0]
    
    if n_num < X.shape[1]:
        scores = np.concatenate([scores, chi2(X[:, n_num:], y)[0]])
        
    return np.nan_to_num(scores, nan=0.0)


def select_features(method, X, raw, y, n_num, k):
    """Return sorted selected feature indices and scores or RFE ranks."""
    if method == "chi_square":
        scores = chi_scores(X, raw, y, n_num)
        
    elif method == "rfe":
        selector = RFE(
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            n_features_to_select=k, step=RFE_STEP
        ).fit(X, y)
        return np.flatnonzero(selector.support_), selector.ranking_
    
    elif method == "rf_importance":
        model = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE,
            n_jobs=N_JOBS
        ).fit(X, y)
        scores = model.feature_importances_
        
    else:
        raise ValueError(method)
    indices = np.argsort(-scores, kind="stable")[:k]
    
    return np.sort(indices), scores

## 5.5 Execute Feature Selection

# Use one stratified training subset for all feature settings.
def run_dataset(dataset, data_dir=ROOT, output_dir=OUT):
    """Run all four feature settings on a shared stratified training subset."""
    gc.collect()
    
    if not check_available_memory()[0]:
        raise MemoryError("Insufficient available RAM before loading.")
    
    X, raw, y, names, n_num = load_training(dataset, data_dir)
    
    indices, _ = train_test_split(
        np.arange(len(y)), train_size=TRAINING_SAMPLE_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )
    
    indices = np.sort(indices)
    
    X_sample, raw_sample, y_sample = X[indices], raw[indices], y[indices]
    
    del X, raw, y
    
    gc.collect()
    
    assert len(np.unique(indices)) == TRAINING_SAMPLE_SIZE
    
    assert np.array_equal(np.unique(y_sample), [0, 1])
    
    p = len(names)
    k = int(np.ceil(p * KEEP_RATIO))
    dest = Path(output_dir) / dataset
    dest.mkdir(parents=True, exist_ok=True)
    
    records = []
    
    selections = {"baseline": np.arange(p)}
    for method in ["baseline", "chi_square", "rfe", "rf_importance"]:
        if not check_available_memory()[0]:
            raise MemoryError("Insufficient available RAM before " + method)
        
        if method == "baseline":
            selected = selections[method]
            metrics = {"Execution Time (s)": 0.0}
            
        else:
            with threadpool_limits(limits=N_JOBS):
                (selected, scores), metrics = measure_operation(
                    select_features, method, X_sample, raw_sample,
                    y_sample, n_num, k
                )
                
            assert len(selected) == k
            
            selections[method] = selected
            
            pd.DataFrame({"Feature Index": np.arange(p), "Feature Name": names,
                          "RFE Rank" if method == "rfe" else "Score": scores,
                          "Selected": np.isin(np.arange(p), selected)
                          }).to_csv(dest / (method + "_ranking.csv"), index=False)
            
        assert len(np.unique(selected)) == len(selected)
        
        assert np.all((selected >= 0) & (selected < p))
        
        records.append({"Dataset": dataset, "Method": method,
                        "Training Samples": len(indices), "Original Features": p,
                        "Selected Features": len(selected),
                        "Reduction (%)": 100 * (1 - len(selected)/p), **metrics})
        
        if method != "baseline" and (
            metrics["Minimum Available RAM (GiB)"] < MIN_AVAILABLE_RAM_GIB
            or metrics["Execution Time (s)"] > SOFT_RUNTIME_LIMIT_SECONDS
        ):
            print("Resource warning:", dataset, method)
            
    # Export only after all four settings complete.
    np.save(dest / "training_indices.npy", indices)
    
    for method, selected in selections.items():
        np.save(dest / (method + "_indices.npy"), selected)
        
    return pd.DataFrame(records)

def main():
    """Execute both datasets and export Notebook 05-compatible artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.concat([
        run_dataset(dataset, args.data_dir, args.output_dir)
        for dataset in DATASETS
    ], ignore_index=True)
    assert len(summary) == 8
    assert not summary.duplicated(subset=['Dataset', 'Method']).any()
    summary.to_csv(args.output_dir / 'feature_selection_summary.csv', index=False)
    settings = dict(
        random_state=RANDOM_STATE,
        training_sample_size=TRAINING_SAMPLE_SIZE,
        keep_ratio=KEEP_RATIO,
        rfe_step=RFE_STEP,
        rf_n_estimators=RF_N_ESTIMATORS,
        n_jobs=N_JOBS
    )
    (args.output_dir / 'settings.json').write_text(
        json.dumps(settings, indent=4), encoding='utf-8'
    )
    print(summary.round(4).to_string(index=False))
    print(f'Feature selection results saved to {args.output_dir}')


if __name__ == '__main__':
    main()