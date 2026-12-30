import os
import sys
import argparse
import numpy as np
import pandas as pd
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deepod.models.tabular import DeepSVDD, REPEN, RDP, RCA, GOAD, NeuTraL, SLAD, DeepIsolationForest
from baselines.icl import ICL
from baselines.dte import DTECategorical
from pyod.models.ecod import ECOD
from pyod.models.pca import PCA
from pyod.models.knn import KNN
from pyod.models.iforest import IForest
from evaluate.data_utils import load_data, DATA_MAP, df_to_numpy, get_text_columns

DEEPOD_METHODS = {
    'ecod': ECOD(),
    'knn': KNN(),
    'iforest': IForest(),
    'pca': PCA(),
    'deepsvdd': DeepSVDD(),
    'repen': REPEN(),
    'rdp': RDP(),
    'rca': RCA(),
    'goad': GOAD(),
    'neutural': NeuTraL(),
    'icl': ICL(),
    'dif': DeepIsolationForest(),
    'slad': SLAD(),
    'dte': DTECategorical(),
}


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default='wine',
                        choices=[d.lower() for d in DATA_MAP.keys()],
                        help="Dataset name")
    parser.add_argument("--exp_dir", type=str, default=None)
    parser.add_argument("--setting", type=str, default='semi_supervised',
                        choices=['semi_supervised', 'unsupervised'])
    parser.add_argument("--normalize", action='store_true', default=False)
    parser.add_argument("--text_encoding", type=str, default='word2vec',
                        choices=['tfidf', 'word2vec', 'bag_of_words'])
    parser.add_argument("--data_dir", type=str, default='dataset')
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--split_idx", type=int, default=None)
    parser.add_argument("--cat_encoding", type=str, default='one_hot',
                        choices=['one_hot', 'ordinal'])
    return parser.parse_args()


def get_run_name(args, method):
    if args.normalize:
        run_name = '{}_normalized'.format(method)
    else:
        run_name = method
    if args.cat_encoding == 'ordinal':
        run_name += '_ordinal'
    if args.dataset in ['fakejob', 'fakenews']:
        run_name += '_{}'.format(args.text_encoding)
    return run_name


def benchmark(args):
    from pathlib import Path

    X_train, X_test, y_train, y_test = load_data(args)

    if args.exp_dir is None:
        args.exp_dir = Path('exp') / args.dataset / args.setting / \
                       'split{}'.format(args.n_splits) / 'split{}'.format(args.split_idx)

    args.exp_dir = Path(args.exp_dir)
    args.exp_dir.mkdir(parents=True, exist_ok=True)

    score_dir = args.exp_dir / 'scores'
    score_dir.mkdir(exist_ok=True)
    (args.exp_dir / 'run_time' / 'train').mkdir(parents=True, exist_ok=True)
    (args.exp_dir / 'run_time' / 'test').mkdir(parents=True, exist_ok=True)

    n_train = X_train.shape[0]
    X = pd.concat([X_train, X_test], axis=0)

    textual_columns = get_text_columns(args.dataset)

    X_np = df_to_numpy(X, args.dataset, method=args.cat_encoding,
                       normalize_numbers=args.normalize,
                       textual_encoding=args.text_encoding,
                       textual_columns=textual_columns)
    X_train_np = X_np[:n_train]
    X_test_np = X_np[n_train:]

    X_ord = df_to_numpy(X, args.dataset, method='ordinal',
                        normalize_numbers=args.normalize,
                        textual_encoding=args.text_encoding,
                        textual_columns=textual_columns)
    X_train_ord = X_ord[:n_train]
    X_test_ord = X_ord[n_train:]

    for name, clf in DEEPOD_METHODS.items():
        score_path = score_dir / '{}.npy'.format(get_run_name(args, name))
        train_time_path = args.exp_dir / 'run_time' / 'train' / '{}.txt'.format(get_run_name(args, name))
        test_time_path = args.exp_dir / 'run_time' / 'test' / '{}.txt'.format(get_run_name(args, name))

        if name == 'icl' and args.dataset in ['mulcross', 'covertype', 'http', 'smtp']:
            clf = ICL(num_epochs=80)
        if name == 'icl' and args.dataset in ['http', 'smtp']:
            clf = ICL(num_epochs=40)

        try:
            print('Training {} on {} (Split {})...'.format(name, args.dataset, args.split_idx))
            if name == 'slad':
                t0 = time.time(); clf.fit(X_train_ord, y=None); train_time = time.time() - t0
                t0 = time.time(); scores = clf.decision_function(X_test_ord); test_time = time.time() - t0
            elif name in ('icl', 'dte'):
                t0 = time.time(); clf.fit(X_train_ord, y_train=None); train_time = time.time() - t0
                t0 = time.time(); scores = clf.decision_function(X_test_ord); test_time = time.time() - t0
            else:
                t0 = time.time(); clf.fit(X_train_np, y=None); train_time = time.time() - t0
                t0 = time.time(); scores = clf.decision_function(X_test_np); test_time = time.time() - t0

            if name == 'pca' and np.isinf(scores).any():
                print('Inf in PCA scores — retrying with n_components=mle')
                clf = PCA(n_components='mle')
                t0 = time.time(); clf.fit(X_train_np, y=None); train_time = time.time() - t0
                t0 = time.time(); scores = clf.decision_function(X_test_np); test_time = time.time() - t0

            np.save(score_path, scores)
            train_time_path.write_text(str(train_time))
            test_time_path.write_text(str(test_time))

        except Exception as e:
            print('Error in training {}: {}'.format(name, e))
            continue


def main():
    args = get_args()
    if args.split_idx is None:
        for i in range(args.n_splits):
            args.split_idx = i
            args.exp_dir = None
            benchmark(args)
    else:
        benchmark(args)


if __name__ == '__main__':
    main()
