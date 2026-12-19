"""Bias analysis across sex and age groups, plus two mitigation strategies."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from .config import HIGH_CLASS, RECALL_SAFETY_TARGET
from .estimators import decide
from .preprocessing import age_group

GAP_LIMIT = 0.05  # 5 percentage points


def group_table(X, y_true, y_pred, attribute):
    """Per-group accuracy, High-risk recall/F1 and macro F1 for 'sex' or 'age_group'."""
    groups = X["sex"].values if attribute == "sex" else age_group(X["age_years"])
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for g in sorted(set(groups)):
        m = groups == g
        rows.append({
            "attribute": attribute, "group": g, "n": int(m.sum()),
            "n_high": int((y_true[m] == HIGH_CLASS).sum()),
            "accuracy": float((y_true[m] == y_pred[m]).mean()),
            "high_recall": float(recall_score(y_true[m], y_pred[m], labels=[HIGH_CLASS], average="macro", zero_division=0)),
            "high_f1": float(f1_score(y_true[m], y_pred[m], labels=[HIGH_CLASS], average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_true[m], y_pred[m], average="macro")),
        })
    return pd.DataFrame(rows)


def gap_summary(table):
    """Largest between-group gap (max - min) per metric; flags gaps above 5 points."""
    out = []
    for attr, sub in table.groupby("attribute"):
        for metric in ("accuracy", "high_recall", "high_f1", "macro_f1"):
            lo, hi = sub[metric].min(), sub[metric].max()
            out.append({"attribute": attr, "metric": metric,
                        "lowest_group": sub.loc[sub[metric].idxmin(), "group"],
                        "highest_group": sub.loc[sub[metric].idxmax(), "group"],
                        "gap": float(hi - lo), "flag": bool(hi - lo > GAP_LIMIT)})
    return pd.DataFrame(out)


def balance_age_groups(X, y, seed=42):
    """Mitigation A: resample the training set (with replacement) so every age
    group has as many patients as the largest one."""
    groups = age_group(X["age_years"])
    sizes = pd.Series(groups).value_counts()
    rng = np.random.default_rng(seed)
    idx = []
    for g, n in sizes.items():
        members = np.where(groups == g)[0]
        idx.append(members)
        if n < sizes.max():
            idx.append(rng.choice(members, sizes.max() - n, replace=True))
    idx = np.concatenate(idx)
    return X.iloc[idx].reset_index(drop=True), pd.Series(np.asarray(y)[idx]).reset_index(drop=True)


def group_thresholds(proba_val, y_val, X_val, base_threshold, target=RECALL_SAFETY_TARGET):
    """Mitigation B: age-group-specific High-risk thresholds. Every group starts at
    the global threshold; a group whose VALIDATION High-risk recall is below the
    target gets a lower threshold (more cautious) until it reaches the target.
    Thresholds are never raised, so no group is made less safe."""
    groups = age_group(X_val["age_years"])
    y_val = np.asarray(y_val)
    out = {}
    for g in sorted(set(groups)):
        m = groups == g
        t = float(base_threshold)
        while t > 0.05:
            pred = decide(proba_val[m], t)
            if recall_score(y_val[m], pred, labels=[HIGH_CLASS], average="macro", zero_division=0) >= target:
                break
            t = round(t - 0.01, 2)
        out[g] = round(t, 2)
    return out
