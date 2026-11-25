"""
Preprocessing module for NIDS comparative evaluation.
Handles data loading, cleaning, encoding, scaling, and splitting
for UNSW-NB15 and CICIDS2017 datasets.
"""

from pathlib import Path
import argparse
import gc
import json
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Stratified train-test split configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Official 49 UNSW-NB15 column names
UNSW_COLUMNS = [
    'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes',
    'dbytes', 'sttl', 'dttl', 'sloss', 'dloss', 'service', 'sload', 'dload',
    'spkts', 'dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb', 'smeansz', 'dmeansz',
    'trans_depth', 'res_bdy_len', 'sjit', 'djit', 'stime', 'ltime', 'sintpkt',
    'dintpkt', 'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports', 'ct_state_ttl',
    'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst',
    'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
    'ct_dst_src_ltm', 'attack_cat', 'label'
]

# Identifier and target-related columns excluded from model inputs
UNSW_DROP = ['srcip', 'sport', 'dstip', 'dsport', 'stime', 'ltime', 'stcpb', 'dtcpb', 'attack_cat']

# Categorical features to one-hot encode
UNSW_CAT = ['proto', 'state', 'service']

# CICIDS2017 input files in the configured loading order
CICIDS_FILES = [
    'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
    'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
    'Friday-WorkingHours-Morning.pcap_ISCX.csv',
    'Monday-WorkingHours.pcap_ISCX.csv',
    'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
    'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
    'Tuesday-WorkingHours.pcap_ISCX.csv',
    'Wednesday-workingHours.pcap_ISCX.csv',
]

# Redundant features identified during notebook investigation
CICIDS_REDUNDANT = ['Subflow Fwd Packets', 'Subflow Bwd Packets',
                    'SYN Flag Count', 'CWE Flag Count', 'Fwd Header Length.1']


# ============================================================
# Shared Validation Functions
# ============================================================

def validate_split(train, test, y_train, y_test, total):
    """
    Validate the stratified train-test split.

    Args:
        train (pd.DataFrame): Training features.
        test (pd.DataFrame): Testing features.
        y_train (pd.Series): Training labels.
        y_test (pd.Series): Testing labels.
        total (int): Total cleaned records.

    Returns:
        None: Raises AssertionError if validation fails.
    """
    assert train.index.equals(y_train.index)
    assert test.index.equals(y_test.index)
    assert train.columns.equals(test.columns)
    assert train.index.intersection(test.index).empty
    assert len(train) + len(test) == total
    assert y_train.isin([0, 1]).all() and y_test.isin([0, 1]).all()


def validate_matrix(matrix, labels, names):
    """
    Validate feature dimensions, names and finite values.

    Args:
        matrix: Dense or sparse feature matrix.
        labels (pd.Series): Corresponding binary labels.
        names (list): Ordered feature names.

    Returns:
        None: Raises AssertionError if validation fails.
    """
    assert matrix.shape == (len(labels), len(names))
    assert len(names) == len(set(names))
    assert np.isfinite(matrix.data if sparse.issparse(matrix) else matrix).all()


# ============================================================
# UNSW-NB15
# ============================================================

def load_unsw_nb15(data_dir):
    """
    Load and merge the four UNSW-NB15 CSV files in order.

    Args:
        data_dir (str or Path): Raw dataset directory.

    Returns:
        pd.DataFrame: Merged dataset with 49 columns.
    """
    return pd.concat([pd.read_csv(Path(data_dir) / f'UNSW-NB15_{i}.csv',
header=None, names=UNSW_COLUMNS, low_memory=False)
                      for i in range(1, 5)], ignore_index=True)


def clean_unsw_nb15(df):
    """
    Clean UNSW-NB15 data.

        Steps:
            1. Treat service-related missing and invalid values.
            2. Remove identifiers and attack category.
            3. Remove exact duplicates and conflicting records.
            4. Validate the cleaned dataset.

    Args:
        df (pd.DataFrame): Raw UNSW-NB15 dataset.

    Returns:
        tuple: Cleaned DataFrame, duplicate count and conflict count.
    """
    # Treat missing FTP login values and convert to a binary indicator
    df['is_ftp_login'] = (df['is_ftp_login'].fillna(0) > 0).astype(int)

    # Replace missing HTTP method counts with zero
    df['ct_flw_http_mthd'] = df['ct_flw_http_mthd'].fillna(0)

    # Convert blank FTP command counts to zero and reject unexpected values
    commands = df['ct_ftp_cmd'].astype(str).str.strip()
    
    numeric = pd.to_numeric(commands, errors='coerce')
    
    assert not (numeric.isna() & (commands != '')).any(), 'Unexpected FTP command values.'
    
    df['ct_ftp_cmd'] = numeric.fillna(0).astype(int)

    # Port conversion is unnecessary because both port columns are removed.
    df = df.drop(columns=UNSW_DROP)
    
    assert not df.isna().any().any()
    assert df['label'].isin([0, 1]).all()

    # Record the row count before cleaning
    before = len(df)

    # Remove exact duplicate records
    df = df.drop_duplicates(keep='first').reset_index(drop=True)
    duplicates = before - len(df)

    # After exact deduplication, repeated feature vectors have conflicting labels
    features = df.columns.drop('label').tolist()
    conflicts = df.duplicated(subset=features, keep=False)
    conflict_count = int(conflicts.sum())

    # Remove all records belonging to conflicting feature groups
    df = df.loc[~conflicts].reset_index(drop=True)
    
    assert not df.duplicated(subset=features).any()
    assert np.isfinite(df.select_dtypes(include=np.number).to_numpy()).all()
    
    print(f'Duplicates removed: {duplicates}; conflicting records removed: {conflict_count}')
    return df, duplicates, conflict_count


def preprocess_unsw_nb15(data_dir, output_dir):
    """
    Execute the UNSW-NB15 preprocessing pipeline.

        Steps:
            1. Load and clean data.
            2. Perform a stratified train-test split.
            3. Fit one-hot encoding and scaling on training data only.
            4. Combine features into float32 CSR matrices.
            5. Validate and save processed data and fitted transformers.

    Args:
        data_dir (str or Path): Raw dataset directory.
        output_dir (str or Path): Processed dataset directory.

    Returns:
        None: Saves processed datasets and metadata to disk.
    """
    df = load_unsw_nb15(data_dir)
    original_rows, original_cols = df.shape
    df, duplicates, conflicts = clean_unsw_nb15(df)
    total = len(df)

    # Separate input features from the binary target
    X, y = df.drop(columns='label'), df['label']

    # Split before fitting any feature transformation
    train, test, yt, yv = train_test_split(X, y, test_size=TEST_SIZE,
                                         random_state=RANDOM_STATE, stratify=y)
    validate_split(train, test, yt, yv, total)

    # Release intermediate data to reduce memory usage
    del df, X, y
    gc.collect()

    # Identify numerical and categorical input features
    numerical = train.select_dtypes(include=np.number).columns.tolist()
    categorical = UNSW_CAT
    assert set(numerical + categorical) == set(train.columns)

    # Fit the encoder on training categories only
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=True,
                            dtype=np.float32, drop=None)
    train_cat = encoder.fit_transform(train[categorical])

    # Transform testing categories using the fitted encoder
    test_cat = encoder.transform(test[categorical])
    encoded = encoder.get_feature_names_out(categorical).tolist()

    # Fit numerical standardisation using training data only
    scaler = StandardScaler()
    train_num = scaler.fit_transform(train[numerical]).astype(np.float32)

    # Apply the fitted scaler and retain float32 precision
    test_num = scaler.transform(test[numerical]).astype(np.float32)

    # Combine numerical and encoded features into sparse CSR matrices
    train_final = sparse.hstack(
        [sparse.csr_matrix(train_num), train_cat],
        format='csr', dtype=np.float32
    )
    test_final = sparse.hstack(
        [sparse.csr_matrix(test_num), test_cat],
        format='csr', dtype=np.float32
    )
    del train_num, test_num, train_cat, test_cat

    # Preserve the final feature order
    names = numerical + encoded

    # Validate matrix dimensions, finite values, format and dtype
    for matrix, labels in [(train_final, yt), (test_final, yv)]:
        validate_matrix(matrix, labels, names)
        assert sparse.isspmatrix_csr(matrix) and matrix.dtype == np.float32

    # Create the output directory and save processed artifacts
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out / 'X_unsw_train.npz', train_final, compressed=True)
    sparse.save_npz(out / 'X_unsw_test.npz', test_final, compressed=True)
    np.save(out / 'y_unsw_train.npy', yt.to_numpy(dtype=np.int8))
    np.save(out / 'y_unsw_test.npy', yv.to_numpy(dtype=np.int8))
    np.save(out / 'X_unsw_train_num_raw.npy', train[numerical].to_numpy(dtype=np.float64))
    np.save(out / 'unsw_train_indices.npy', train.index.to_numpy())
    np.save(out / 'unsw_test_indices.npy', test.index.to_numpy())
    pd.DataFrame({
        'Feature Index': np.arange(len(names)),
        'Feature Name': names,
        'Feature Type': ['Numerical'] * len(numerical)
                        + ['One-Hot Encoded'] * len(encoded)
    }).to_csv(out / 'unsw_feature_names.csv', index=False)
    joblib.dump(encoder, out / 'unsw_encoder.joblib')
    joblib.dump(scaler, out / 'unsw_scaler.joblib')

    # Record preprocessing configuration and dataset statistics
    metadata = dict(dataset='UNSW-NB15', original_records=original_rows,
        cleaned_records=total, total_records_removed=original_rows-total,
        duplicate_records_removed=duplicates, conflicting_records_removed=conflicts,
        original_columns=original_cols, cleaned_input_features=len(train.columns),
        numerical_features=numerical, categorical_features=categorical,
        encoded_categorical_features=len(encoded), final_input_features=len(names),
        training_shape=list(train_final.shape), testing_shape=list(test_final.shape),
        training_class_distribution={str(k): int(v) for k,v in yt.value_counts().sort_index().items()},
        testing_class_distribution={str(k): int(v) for k,v in yv.value_counts().sort_index().items()},
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratified_split=True,
        class_balancing=None, categorical_encoding='OneHotEncoder', numerical_scaling='StandardScaler',
        matrix_format='CSR', matrix_dtype='float32', target_mapping={'0':'Benign','1':'Attack'})
    (out / 'unsw_preprocessing_summary.json').write_text(
        json.dumps(metadata, indent=4), encoding='utf-8'
    )

    # Reload saved sparse matrices to verify serialization
    for filename, matrix in [('X_unsw_train.npz', train_final), ('X_unsw_test.npz', test_final)]:
        loaded = sparse.load_npz(out / filename)
        assert loaded.shape == matrix.shape and loaded.dtype == matrix.dtype
        assert all(
            np.array_equal(getattr(loaded, key), getattr(matrix, key))
            for key in ('data', 'indices', 'indptr')
        )
        del loaded
    print(f'UNSW-NB15: {total} cleaned records; train {train_final.shape}; test {test_final.shape}')
    print(f'Saved to {out}')


# ============================================================
# CICIDS2017
# ============================================================

def load_cicids2017(data_dir):
    """
    Load and merge CICIDS2017 CSV files in the configured order.

    Args:
        data_dir (str or Path): Raw dataset directory.

    Returns:
        pd.DataFrame: Merged dataset with stripped column names.
    """
    # Read CSV files and standardise column names
    frames = []
    for filename in CICIDS_FILES:
        df = pd.read_csv(Path(data_dir) / filename, encoding='utf-8-sig', low_memory=False)
        df.columns = df.columns.str.strip()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean_cicids2017(df):
    """
    Clean CICIDS2017 data.

        Steps:
            1. Replace infinite values and remove missing-value rows.
            2. Remove exact duplicates.
            3. Detect and remove conflicting binary-label records.
            4. Generate binary labels.

    Args:
        df (pd.DataFrame): Raw CICIDS2017 dataset.

    Returns:
        pd.DataFrame: Cleaned dataset with binary labels.
    """
    # Replace infinite numerical values with missing values
    numerical = df.select_dtypes(include=np.number).columns
    df[numerical] = df[numerical].replace([np.inf, -np.inf], np.nan)

    # Record the row count before cleaning
    before = len(df)

    # Remove records containing missing or invalid values
    df = df.dropna().copy()
    print(f'Missing/invalid rows removed: {before-len(df)}')

    # Record the row count before cleaning
    before = len(df)

    # Remove exact duplicate records
    df = df.drop_duplicates().reset_index(drop=True)
    print(f'Duplicates removed: {before-len(df)}')

    # Identify conflicting labels using binary targets and feature-only groups
    features = df.columns.drop('Label').tolist()
    binary = df['Label'].str.strip().str.upper().ne('BENIGN').astype('int8')
    grouped = df.assign(Binary_Label=binary).groupby(features, dropna=False, sort=False).agg(
        Unique_Binary_Labels=('Binary_Label','nunique'), Total_Records=('Binary_Label','size'))

    # Select feature groups containing both benign and attack labels
    keys = grouped[grouped['Unique_Binary_Labels'] > 1].index
    mask = df.set_index(features).index.isin(keys)

    # Remove all records from conflicting groups
    df = df.loc[~mask].reset_index(drop=True)
    print(f'Conflicting records removed: {mask.sum()}')
    assert not df.isna().any().any() and not df.duplicated().any()

    # Map benign traffic to 0 and attack traffic to 1
    df['Binary_Label'] = df['Label'].str.strip().str.upper().ne('BENIGN').astype('int8')
    return df


def preprocess_cicids2017(data_dir, output_dir):
    """
    Execute the CICIDS2017 preprocessing pipeline.

        Steps:
            1. Load and clean data.
            2. Perform a stratified train-test split.
            3. Remove constant and redundant features.
            4. Fit StandardScaler on training data only.
            5. Validate and save raw and scaled feature matrices.

    Args:
        data_dir (str or Path): Raw dataset directory.
        output_dir (str or Path): Processed dataset directory.

    Returns:
        None: Saves processed datasets and fitted scaler to disk.
    """
    df = clean_cicids2017(load_cicids2017(data_dir))
    total = len(df)

    # Separate input features from the binary target
    X, y = df.drop(columns=['Label','Binary_Label']), df['Binary_Label']

    # Split before fitting any feature transformation
    train, test, yt, yv = train_test_split(X, y, test_size=TEST_SIZE,
                                         random_state=RANDOM_STATE, stratify=y)
    validate_split(train, test, yt, yv, total)

    # Release intermediate data to reduce memory usage
    del df, X, y
    gc.collect()

    # Detect constant features using the training partition only
    constants = train.columns[train.nunique(dropna=False) <= 1].tolist()

    # Remove the same constant and redundant columns from both partitions
    remove = constants + CICIDS_REDUNDANT
    train, test = train.drop(columns=remove), test.drop(columns=remove)
    names = train.columns.tolist()

    # Fit numerical standardisation using training data only
    scaler = StandardScaler()

    # Generate standardised training features
    train_scaled = scaler.fit_transform(train)

    # Transform testing features without refitting the scaler
    test_scaled = scaler.transform(test)

    # Validate the final dense matrices
    validate_matrix(train_scaled, yt, names)
    validate_matrix(test_scaled, yv, names)

    # Create the output directory and save processed artifacts
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'X_train.npy', train.to_numpy())
    np.save(out / 'X_test.npy', test.to_numpy())
    np.save(out / 'X_train_scaled.npy', train_scaled)
    np.save(out / 'X_test_scaled.npy', test_scaled)
    np.save(out / 'y_train.npy', yt.to_numpy())
    np.save(out / 'y_test.npy', yv.to_numpy())
    joblib.dump(names, out / 'feature_names.joblib')
    joblib.dump(scaler, out / 'standard_scaler.joblib')
    print(f'CICIDS2017: {total} cleaned records; train {train_scaled.shape}; test {test_scaled.shape}')
    print(f'Saved to {out}')


# ============================================================
# Main Pipeline
# ============================================================

def main():
    """
    Run the selected dataset preprocessing pipelines using command-line options.

    Args:
        None: Options are parsed from the command line.

    Returns:
        None.
    """
    # Configure command-line options for dataset selection and directories
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['unsw','cicids','both'], default='both')
    parser.add_argument(
        '--data-dir', type=Path,
        default=Path(__file__).resolve().parent.parent / 'datasets'
    )
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir / 'processed_data'

    # Execute the selected dataset pipeline
    if args.dataset in ('unsw','both'):
        preprocess_unsw_nb15(args.data_dir / 'UNSW-NB15', output / 'UNSW-NB15')
        gc.collect()

    # Execute the selected dataset pipeline
    if args.dataset in ('cicids','both'):
        preprocess_cicids2017(args.data_dir / 'CICIDS2017', output / 'CICIDS2017')
        gc.collect()


if __name__ == '__main__':
    main()