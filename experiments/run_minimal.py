"""Evaluate existing handwritten models on a shared, fixed watermelon split."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'codes'))
from KNN import KNN
from Logistic_Regression_plus import logistic_model, predict, J_cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/results/minimal.json')
    args = parser.parse_args()
    path = ROOT / 'datasets/watermelon3_0_Ch.csv'
    df = pd.read_csv(path)
    X = df[['密度', '含糖率']].to_numpy(dtype=float)
    y = df['好瓜'].map({'是': 1, '否': 0}).to_numpy()
    if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected finite numeric features and 是/否 labels')
    train, test = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    np.random.seed(42)
    beta = logistic_model(X[train], y[train], method='gradDesc', learning_rate=0.3, num_iterations=1000)
    knn = KNN(k=3)
    knn.fit(X[train], y[train])
    predictions = {'logistic_gradDesc': predict(X[test], beta).ravel().astype(int), 'knn_k3': knn.predict(X[test])}
    report = {
        'source_base_commit': '8e5c935d25d84084ec774b9fc72ce14a86c38714',
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scikit-learn': sklearn.__version__, 'matplotlib': matplotlib.__version__},
        'data_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'features': ['密度', '含糖率'], 'scaling': 'none', 'seed': 42,
        'train_ids': df.iloc[train]['编号'].tolist(), 'test_ids': df.iloc[test]['编号'].tolist(),
        'y_true': y[test].tolist(),
        'parameters': {'logistic_gradDesc': {'learning_rate': 0.3, 'num_iterations': 1000, 'threshold': 0.5}, 'knn_k3': {'k': 3, 'distance': 'euclidean'}},
        'logistic_beta': beta.ravel().tolist(),
        'logistic_train_nll_sum': float(J_cost(X[train], y[train], beta)),
        'metrics': {}
    }
    for name, pred in predictions.items():
        p, r, f, _ = precision_recall_fscore_support(y[test], pred, average='binary', pos_label=1, zero_division=0)
        report['metrics'][name] = {'accuracy': accuracy_score(y[test], pred), 'precision': float(p), 'recall': float(r), 'f1': float(f), 'confusion_matrix_labels_0_1': confusion_matrix(y[test], pred, labels=[0, 1]).tolist(), 'y_pred': pred.tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['metrics'], ensure_ascii=False, indent=2))
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
