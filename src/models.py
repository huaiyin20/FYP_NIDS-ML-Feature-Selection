"""Machine learning model configurations for NIDS comparative evaluation.
Derived from Notebook 06, Section 6.4.
"""

from pathlib import Path
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.base import clone


RANDOM_STATE = 42
N_JOBS = 1
ALGORITHMS = ["Decision Tree", "Random Forest", "XGBoost", "SVM", "KNN"]


def build_models():
    """Return the five original experimental model configurations."""
    return {

        "Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=None,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            max_depth=None,
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE
        ),

        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE,
            verbosity=0
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            cache_size=200,
            probability=False,
            random_state=RANDOM_STATE
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="uniform",
            algorithm="brute",
            metric="euclidean",
            n_jobs=N_JOBS
        )
    }


def create_model(algorithm):
    """Return an independent, unfitted classifier for one experiment."""
    models = build_models()
    assert list(models) == ALGORITHMS
    return clone(models[algorithm])


def save_model_configurations(output_dir):
    """Export all model hyperparameters using the original CSV schema."""
    models = build_models()
    assert list(models) == ALGORITHMS
    records = []
    for model_name, model in models.items():
        for parameter, value in model.get_params().items():
            records.append({
                "Algorithm": model_name,
                "Parameter": parameter,
                "Value": str(value)
            })
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model_configurations.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    return path
