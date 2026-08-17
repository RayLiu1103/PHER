from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import LatentDirichletAllocation
import os
import time
import numpy as np
import pandas as pd
import logging

files = {
        'airfoil': 'reg', 'amazon_employee': 'cls', 'ap_omentum_ovary':'cls',
        'german_credit': 'cls', 'higgs': 'cls',
        'housing_boston': 'reg',
        'lymphography': 'cls',
        'messidor_features': 'cls',
        'openml_620': 'reg', 'pima_indian': 'cls',
        'spam_base': 'cls',
        'spectf': 'cls', 'svmguide3': 'cls',
                 'uci_credit_card': 'cls', 'wine_red': 'cls', 'wine_white': 'cls',
                 'openml_589': 'reg','openml_618': 'reg',
                'minist_fashion':'cls'
             }


def relative_absolute_error(y_test, y_predict):
    y_test = np.array(y_test)
    y_predict = np.array(y_predict)
    error = np.sum(np.abs(y_test - y_predict)) / np.sum(np.abs(np.mean(
        y_test) - y_test))
    return error


for name, task_type in files.items():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s: - %(message)s', datefmt=
        '%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(f'lda_{name}.txt')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(fh)
    logger.info(f'========== Start {name} ({task_type}) ==========')
    outer_means = []

    for repeat in range(5):
        test_data = pd.read_hdf('./../../../data/history/' + name + '.hdf', key='test')
        train_data = pd.read_hdf('./../../../data/history/' + name + '.hdf', key='train')
        scaler = MinMaxScaler(feature_range=(0, 1))
        X_train_ = train_data.iloc[:, :-1].values
        X_train_ = scaler.fit_transform(X_train_)
        y_train_ = train_data.iloc[:, -1].values
        X = test_data.iloc[:, :-1].values
        X = scaler.fit_transform(X)
        y = test_data.iloc[:, -1].values
        if task_type == 'cls':
            lda = LatentDirichletAllocation(n_components=5, random_state=0)
            lda.fit(X_train_)
            X_new = lda.transform(X)
            clf = RandomForestClassifier(random_state=0)
            result = []
            skf = StratifiedKFold(n_splits=5, random_state=0, shuffle=True)
            for train, test in skf.split(X_new, y):
                X_train, y_train, X_test, y_test = X_new[train, :], y[train
                    ], X_new[test, :], y[test]
                clf.fit(X_train, y_train)
                y_predict = clf.predict(X_test)
                result.append(f1_score(y_test, y_predict, average='weighted'))

            this_mean = np.mean(result)
            outer_means.append(this_mean)

            logger.info(name + ':' + task_type)
            logger.info('5 fold f1:' + str(result))
            logger.info('Final F1:' + str(np.mean(result)))
            print(name + ':' + task_type)
            print('5 fold f1:' + str(result))
            print('Final F1:' + str(np.mean(result)))
        if task_type == 'reg':
            lda = LatentDirichletAllocation(n_components=5, random_state=0)
            lda.fit(X_train_)
            X_new = lda.transform(X)
            kf = KFold(n_splits=5, random_state=0, shuffle=True)
            reg = RandomForestRegressor(random_state=0, max_depth=7)
            rae_list = []
            for train, test in kf.split(X_new):
                X_train, y_train, X_test, y_test = X_new[train, :], y[train
                    ], X_new[test, :], y[test]
                reg.fit(X_train, y_train)
                y_predict = reg.predict(X_test)
                rae_list.append(1 - relative_absolute_error(y_test, y_predict))

            this_mean = np.mean(rae_list)
            outer_means.append(this_mean)

            logger.info(name + ':' + task_type)
            logger.info('5 fold rae:' + str(rae_list))
            logger.info('Final rae:' + str(np.mean(rae_list)))
            print(name + ':' + task_type)
            print('5 fold rae:', rae_list)
            print('Final rae:', np.mean(rae_list))

        logger.info('------------------------------------------------')
        print('------------------------------------------------')

    final_mean = np.mean(outer_means)
    final_std = np.std(outer_means, ddof=1)
    metric = "F1" if task_type == "cls" else "RAE"
    logger.info(f"Final {metric} over 5 runs: {final_mean:.4f} ± {final_std:.4f}")
    print(f"✅ Final {metric} for {name}: {final_mean:.4f} ± {final_std:.4f}")
    logger.info('=================================================')
