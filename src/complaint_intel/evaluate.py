"""Scoring helpers shared by every notebook."""
import numpy as np
from sklearn.metrics import f1_score


def paired_bootstrap(y_true, pred_a, pred_b, n_resamples=1000, seed=0):
    """Is model A's macro-F1 really higher than model B's, or could the gap be luck?

    Builds `n_resamples` new validation sets the same size as the real one by picking complaints at
    random, with replacement, and scores both models on each. Both are scored on the same draw
    ("paired"), so the luck of which complaints were drawn cancels out.

    Returns: A minus B on the real data, the 2.5th and 97.5th percentiles of A minus B over the draws
    (a 95% interval), and the share of draws in which A wins. If the interval excludes 0, the
    difference is unlikely to be luck.
    """
    y_true, pred_a, pred_b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    labels = np.unique(np.concatenate([y_true, pred_a, pred_b]))
    # Turn category names into numbers 0, 1, 2, ... once: scoring numbers is much faster than scoring text
    y, a, b = (np.searchsorted(labels, v) for v in (y_true, pred_a, pred_b))
    ids = np.arange(len(labels))

    def macro_f1(t, p):
        return f1_score(t, p, labels=ids, average="macro", zero_division=0)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        draw = rng.integers(0, len(y), len(y))      # complaint positions, picked at random with replacement
        diffs[i] = macro_f1(y[draw], a[draw]) - macro_f1(y[draw], b[draw])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return macro_f1(y, a) - macro_f1(y, b), low, high, (diffs > 0).mean()