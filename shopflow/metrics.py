import threading
import time
import tracemalloc
import numpy as np
import psutil
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def estimators(settings):
    return {
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=settings.seed),
        'Decision Tree': DecisionTreeClassifier(max_depth=settings.tree_depth, min_samples_leaf=5,
                                                class_weight='balanced', random_state=settings.seed),
        'Random Forest': RandomForestClassifier(n_estimators=settings.forest_trees, max_depth=12,
                                                min_samples_leaf=3, class_weight='balanced',
                                                n_jobs=1, random_state=settings.seed)
    }

def measured_fit(model, X_train, y_train, X_test):
    """RSS sampled every 10 ms; Python allocator peak reported separately."""
    process = psutil.Process()
    baseline = process.memory_info().rss
    readings = [baseline]
    done = threading.Event()
    def sample():
        while not done.wait(.01): readings.append(process.memory_info().rss)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    tracemalloc.start()
    start = time.perf_counter()
    try:
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        predict_start = time.perf_counter()
        probabilities = model.predict_proba(X_test)[:, 1]
        predict_seconds = time.perf_counter()-predict_start
        _, python_peak = tracemalloc.get_traced_memory()
        readings.append(process.memory_info().rss)
    finally:
        tracemalloc.stop()
        done.set()
        thread.join()
    return probabilities, {'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
                           'runtime_seconds': fit_seconds+predict_seconds,
                           'rss_peak_mb': max(readings)/2**20,
                           'rss_delta_mb': max(0, max(readings)-baseline)/2**20,
                           'python_peak_mb': python_peak/2**20}

def quality(y, probabilities, threshold=.5):
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {'accuracy': accuracy_score(y, predicted),
            'precision': precision_score(y, predicted, zero_division=0),
            'recall': recall_score(y, predicted, zero_division=0),
            'f1': f1_score(y, predicted, zero_division=0),
            'roc_auc': roc_auc_score(y, probabilities),
            'average_precision': average_precision_score(y, probabilities),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}

def bootstrap_f1(y, probabilities, threshold=.5, seed=42, repetitions=1000):
    """Test-row bootstrap, fixed predictions; no refitting or tuning on test labels."""
    y = np.asarray(y)
    pred = np.asarray(probabilities) >= threshold
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repetitions):
        ids = rng.integers(0, len(y), size=len(y))
        truth, p = y[ids], pred[ids]
        tp = np.count_nonzero((truth == 1) & p)
        denom = np.count_nonzero(truth == 1) + np.count_nonzero(p)
        scores.append(2*tp/denom if denom else 0.)
    return [float(x) for x in np.quantile(scores, [.025, .975])]

def paired_tests(y, probabilities, threshold=.5):
    """Exact McNemar test on paired errors, Holm correction for three comparisons."""
    names = list(probabilities)
    y = np.asarray(y)
    results = []
    for i, first in enumerate(names):
        for second in names[i+1:]:
            a = (np.asarray(probabilities[first]) >= threshold) == y
            b = (np.asarray(probabilities[second]) >= threshold) == y
            n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
            p = float(binomtest(min(n01, n10), n01+n10, .5).pvalue) if n01+n10 else 1.
            results.append({'first': first, 'second': second, 'first_only_correct': n10,
                            'second_only_correct': n01, 'p_value': p})
    ordered = sorted(results, key=lambda x: x['p_value'])
    previous = 0.
    for rank, row in enumerate(ordered):
        row['p_holm'] = min(1., max(previous, row['p_value']*(len(ordered)-rank)))
        previous = row['p_holm']
    return results
