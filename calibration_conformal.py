"""K7 (Platt calibration) and K8 (split conformal) helpers. No patient data in this file.

Used by 06_Calibration_and_Conformal.ipynb and later by the missingness (K9) and final (K10) notebooks.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             precision_score, recall_score, f1_score)

EPS = 1e-6


def probability_to_logit(p, eps=EPS):
    p = np.clip(np.asarray(p, dtype="float64"), eps, 1 - eps)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(raw_prob, y, seed=42):
    """One logistic mapping on logit(raw score). Fit on the calibration subset only."""
    y = np.asarray(y)
    assert set(np.unique(y)) == {0, 1}, "calibration subset needs both classes"
    c = LogisticRegression(max_iter=1000, random_state=seed)
    c.fit(probability_to_logit(raw_prob), y)
    return c


def apply_platt(calibrator, raw_prob, eps=EPS):
    return calibrator.predict_proba(probability_to_logit(raw_prob, eps))[:, 1]


def conformal_cutoff(p, y, alpha):
    """Split-conformal cutoff q on score s = 1 - P(true class). Same rule as utils.fit_conformal."""
    p = np.asarray(p, dtype="float64"); y = np.asarray(y)
    assert len(p) == len(y) > 0 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    s = 1 - np.where(y == 1, p, 1 - p)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return 1.0 if k > n else float(np.sort(s)[k - 1])


def prediction_sets(p, q):
    p = np.asarray(p, dtype="float64")
    inc0 = p <= q
    inc1 = (1 - p) <= q
    return inc0, inc1, inc0.astype(int) + inc1.astype(int)


def _safe(fn, y, s):
    y = np.asarray(y)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(fn(y, s))


def conformal_diagnostics(y, p_cal, q):
    """Coverage, abstention and retained metrics. Retained decision = the singleton label.
    AP/AUROC are NaN when a subset lacks both classes (no fallback)."""
    y = np.asarray(y); p_cal = np.asarray(p_cal)
    inc0, inc1, size = prediction_sets(p_cal, q)
    covered = np.where(y == 1, inc1, inc0)
    keep = size == 1
    pred = inc1[keep].astype(int)          # singleton {1} -> 1, singleton {0} -> 0
    yk = y[keep]
    out = {
        "n": int(len(y)), "coverage": float(covered.mean()),
        "abstention_rate": float((~keep).mean()),
        "n_retained": int(keep.sum()), "n_abstained": int((~keep).sum()),
        "n_both": int((size == 2).sum()), "n_empty": int((size == 0).sum()),
        "mean_set_size": float(size.mean()),
        "retained_pos": int(yk.sum()), "retained_neg": int((yk == 0).sum()),
        "retained_precision": float(precision_score(yk, pred, zero_division=0)) if keep.any() else float("nan"),
        "retained_recall": float(recall_score(yk, pred, zero_division=0)) if keep.any() else float("nan"),
        "retained_f1": float(f1_score(yk, pred, zero_division=0)) if keep.any() else float("nan"),
        "retained_auprc": _safe(average_precision_score, yk, p_cal[keep]),
        "retained_auroc": _safe(roc_auc_score, yk, p_cal[keep]),
    }
    return out


def prob_metrics(y, p):
    return {"Brier": float(brier_score_loss(y, p)),
            "AUPRC": float(average_precision_score(y, p)),
            "AUROC": float(roc_auc_score(y, p))}
