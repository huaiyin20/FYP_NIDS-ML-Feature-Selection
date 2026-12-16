# NIDS-ML-Feature-Selection
Comparative evaluation of 5 machine learning algorithms and 3 feature selection techniques for network intrusion detection across 2 benchmark datasets.

# Environment Setup
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check

# Running the project
1. Preprocessing
python src/preprocessing.py --dataset both --output-dir verification/processed_data

2. Feature Selection
python src/feature_selection.py --data-dir verification/processed_data --output-dir verification/feature_selection

3. Model Training and Evaluation
python src/run_experiments.py --data-dir verification/processed_data --feature-dir verification/feature_selection --output-dir verification/model_evaluation