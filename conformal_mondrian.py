"""Class-conditional (Mondrian) split conformal: one cutoff per true class. Secondary variant, post-processing only.
Applied to CALIBRATED probabilities; cutoffs are fit on the validation conformal subset and frozen before the test run.
Anchor-level: no patient-level guarantee. Contains no patient data."""
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score


def class_cutoffs(p_cal, y, alpha):
    p_cal = np.asarray(p_cal, dtype="float64"); y = np.asarray(y)
    q = {}
    for k in (0, 1):
        s = (1 - p_cal[y == 1]) if k == 1 else p_cal[y == 0]      # 1 - P(true class)
        n = len(s)
        assert n > 0, f"no examples of class {k}"
        r = int(np.ceil((n + 1) * (1 - alpha)))
        q[k] = 1.0 if r > n else float(np.sort(s)[r - 1])
        q[f"n_{k}"] = int(n)
    return q


def class_sets(p_cal, q):
    p_cal = np.asarray(p_cal, dtype="float64")
    inc0 = p_cal <= q[0]          # label 0 included if 1 - P(0) <= q0
    inc1 = (1 - p_cal) <= q[1]    # label 1 included if 1 - P(1) <= q1
    return inc0, inc1, inc0.astype(int) + inc1.astype(int)


def class_diagnostics(y, p_cal, q):
    y = np.asarray(y)
    inc0, inc1, size = class_sets(p_cal, q)
    pos, neg = y == 1, y == 0
    keep = size == 1
    pred = inc1[keep].astype(int); yk = y[keep]
    return {"n": int(len(y)),
            "coverage_positives": float(inc1[pos].mean()), "coverage_negatives": float(inc0[neg].mean()),
            "coverage_overall": float(np.where(pos, inc1, inc0).mean()),
            "share_singleton_1": float(((size == 1) & inc1).mean()), "share_singleton_0": float(((size == 1) & inc0).mean()),
            "share_both": float((size == 2).mean()), "share_empty": float((size == 0).mean()),
            "abstention_rate": float((~keep).mean()),
            "pos_abstained": float((~keep)[pos].mean()), "neg_abstained": float((~keep)[neg].mean()),
            "retained_precision": float(precision_score(yk, pred, zero_division=0)) if keep.any() else np.nan,
            "retained_recall": float(recall_score(yk, pred, zero_division=0)) if keep.any() else np.nan,
            "retained_f1": float(f1_score(yk, pred, zero_division=0)) if keep.any() else np.nan,
            "n_retained": int(keep.sum())}
