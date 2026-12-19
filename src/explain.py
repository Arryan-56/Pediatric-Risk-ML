"""Interpretability: global permutation importance and per-prediction top-3
explanations (model-agnostic, works for whichever model is selected)."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer

from .config import RISK_LEVELS, SYMPTOMS, VITAL_COLS

# readable names for every raw input feature
FEATURE_LABELS = {**SYMPTOMS, "age_years": "Age", "sex": "Sex",
                  "vaccination_status": "Vaccination status",
                  "temperature_c": "Body temperature", "resp_rate": "Breathing rate",
                  "spo2": "Oxygen saturation (SpO2)"}


def global_importance(model, X_val, y_val, n_repeats=5, seed=42, n_rows=2500):
    """Permutation importance on raw input features: drop in macro-F1 when a
    feature is shuffled. Returns a DataFrame sorted by importance."""
    idx = np.random.default_rng(seed).choice(len(X_val), size=min(n_rows, len(X_val)), replace=False)
    Xs, ys = X_val.iloc[idx], np.asarray(y_val)[idx]
    scorer = make_scorer(f1_score, average="macro")
    res = permutation_importance(model, Xs, ys, scoring=scorer, n_repeats=n_repeats, random_state=seed, n_jobs=1)
    df = pd.DataFrame({"feature": X_val.columns, "label": [FEATURE_LABELS[c] for c in X_val.columns],
                       "importance": res.importances_mean, "std": res.importances_std})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def _describe(col, value):
    if col in VITAL_COLS:
        unit = {"temperature_c": " °C", "resp_rate": " breaths/min", "spo2": " %"}[col]
        return f"{FEATURE_LABELS[col]}: {value:g}{unit}"
    if col == "age_years":
        return f"Age: {value:g} years"
    if col == "vaccination_status":
        return f"Vaccination: {str(value).replace('_', ' ')}"
    return FEATURE_LABELS[col]


def local_explanation(model, row: pd.DataFrame, class_idx: int, X_ref: pd.DataFrame, top_k=3):
    """Two-sided occlusion explanation for one patient. For each reported feature
    (symptom present, vital measured, vaccination gap) we measure
      drop = P(class | patient) - P(class | patient without the feature)
      gain = P(class | blank patient + the feature) - P(class | blank patient)
    and use their average, so features still show up when several signs overlap
    and the probability is already saturated. The top_k largest values are returned."""
    base = row.iloc[0]
    blank = base.copy()
    for col in row.columns:
        if col in SYMPTOMS:
            blank[col] = 0.0
        elif col in VITAL_COLS:
            blank[col] = X_ref[col].median()
        elif col == "vaccination_status":
            blank[col] = "up_to_date"
    off, on, cols = [], [], []
    for col in row.columns:
        v = base[col]
        if col in SYMPTOMS:
            if v != 1:
                continue
        elif col in VITAL_COLS:
            if pd.isna(v):
                continue
        elif col == "vaccination_status":
            if v == "up_to_date":
                continue
        else:
            continue
        a = base.copy(); a[col] = blank[col]
        b = blank.copy(); b[col] = v
        off.append(a); on.append(b); cols.append(col)
    if not cols:
        return []
    batch = pd.DataFrame([base, blank] + off + on).reset_index(drop=True)
    for c in row.columns:
        if c not in ("sex", "vaccination_status"):
            batch[c] = pd.to_numeric(batch[c])
    proba = model.predict_proba(batch)[:, class_idx]
    n = len(cols)
    drops = proba[0] - proba[2:2 + n]
    gains = proba[2 + n:] - proba[1]
    score = (drops + gains) / 2
    order = np.argsort(-score)[:top_k]
    return [{"feature": cols[i], "text": _describe(cols[i], base[cols[i]]),
             "contribution": float(score[i])} for i in order if score[i] > 1e-3]
