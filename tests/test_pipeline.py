"""Non-destructive functional smoke tests. Run from the project root."""
import sys
from pathlib import Path
import tempfile
import gc
import unittest
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from preprocessing import clean_cicids2017, validate_matrix, validate_split
from feature_selection import select_features
from evaluation import calculate_detection_metrics, evaluate_configuration
from run_experiments import load_dataset, ALGORITHMS

class PipelineTests(unittest.TestCase):
    def test_cleaning(self):
        df = pd.DataFrame({'a':[1.,1.,2.,3.,3.,np.inf], 'b':[1.,1.,2.,3.,3.,4.], 'Label':['BENIGN','BENIGN','Attack','BENIGN','Attack','Attack']})
        cleaned = clean_cicids2017(df)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned.Binary_Label.tolist(), [0,1])

    def test_metrics(self):
        m = calculate_detection_metrics([0,0,1,1], [0,1,1,1])
        self.assertEqual((m['tn'],m['fp'],m['fn'],m['tp']), (1,1,0,2))
        for key, expected in {'accuracy':.75,'precision':2/3,'recall':1.,'f1_score':.8,'fpr':.5}.items():
            self.assertAlmostEqual(m[key], expected)

    def test_feature_selection_and_training(self):
        X,y = make_classification(n_samples=240,n_features=8,n_informative=5,random_state=42)
        raw, test, yt, ys = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
        scaler = StandardScaler().fit(raw)
        train, test = scaler.transform(raw), scaler.transform(test)
        names = [f'f{i}' for i in range(8)]
        for dataset in ['CICIDS2017','UNSW-NB15']:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); dest = root / dataset; dest.mkdir()
                if dataset == 'CICIDS2017':
                    np.save(dest/'X_train_scaled.npy',train); np.save(dest/'X_test_scaled.npy',test)
                    np.save(dest/'y_train.npy',yt); np.save(dest/'y_test.npy',ys)
                    joblib.dump(names,dest/'feature_names.joblib')
                else:
                    sparse.save_npz(dest/'X_unsw_train.npz',sparse.csr_matrix(train)); sparse.save_npz(dest/'X_unsw_test.npz',sparse.csr_matrix(test))
                    np.save(dest/'y_unsw_train.npy',yt); np.save(dest/'y_unsw_test.npy',ys)
                    pd.DataFrame({'Feature Name':names}).to_csv(dest/'unsw_feature_names.csv',index=False)
                a,b,c,d,n = load_dataset(dataset,root,{dataset:np.arange(len(yt))})
                try:
                    validate_matrix(a,c,n); validate_matrix(b,d,n)
                    for method in ['baseline','chi_square','rfe','rf_importance']:
                        idx = np.arange(8) if method == 'baseline' else select_features(method,a,raw,c,8,4)[0]
                        self.assertEqual(len(np.unique(idx)),8 if method=='baseline' else 4)
                        self.assertTrue(np.all((idx>=0)&(idx<8)))
                        for algorithm in ALGORITHMS:
                            with self.subTest(dataset=dataset,method=method,algorithm=algorithm):
                                r = evaluate_configuration(dataset,algorithm,method,a,b,c,d,idx)
                                self.assertEqual(r['tn']+r['fp']+r['fn']+r['tp'],len(d))
                                for key in ['accuracy','precision','recall','f1_score','fpr']:
                                    self.assertTrue(0<=r[key]<=1)
                                for key in ['training_time_s','prediction_time_s','detection_time_ms']:
                                    self.assertTrue(np.isfinite(r[key]) and r[key]>=0)
                                print(f'PASS: {dataset} / {method} / {algorithm}',flush=True)
                finally:
                    # Release the mapped test file before Windows removes it.
                    del a, b, c, d, n
                    gc.collect()

if __name__ == '__main__':
    unittest.main(verbosity=2)