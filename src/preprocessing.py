"""Data preparation: age filter, risk-category mapping, splits, feature
engineering and the scikit-learn preprocessing transformer."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (MAX_AGE, RAW_FEATURES, RISK_LEVELS, RISK_MAP, SEED,
                     SYMPTOM_COLS, VITAL_COLS)

# ----------------------------------------------------------------- step 1: filter + mapping
def prepare_dataset(raw: pd.DataFrame):
    """Apply the client scope (age <= 12) and map each diagnosis to a risk class.
    Returns (X, y, info) with y as integer codes Low=0, Moderate=1, High=2."""
    n_raw = len(raw)
    df = raw[raw["age_years"] <= MAX_AGE].copy()
    df["risk_category"] = df["pathology"].map(RISK_MAP)
    assert df["risk_category"].notna().all(), "unmapped diagnosis found"
    y = df["risk_category"].map({r: i for i, r in enumerate(RISK_LEVELS)}).astype(int)
    X = df[RAW_FEATURES].reset_index(drop=True)
    info = {"rows_raw": n_raw, "rows_after_age_filter": len(df), "rows_removed": n_raw - len(df)}
    return X, y.reset_index(drop=True), info, df.reset_index(drop=True)


def split_data(X, y, seed=SEED):
    """70 / 15 / 15 stratified train / validation / test split (fixed seed)."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return (X_tr.reset_index(drop=True), y_tr.reset_index(drop=True),
            X_va.reset_index(drop=True), y_va.reset_index(drop=True),
            X_te.reset_index(drop=True), y_te.reset_index(drop=True))


def age_group(age):
    """Age bands used by feature engineering and the bias analysis."""
    age = np.asarray(age, dtype=float)
    return np.select([age < 1, age < 5], ["<1 year", "1-4 years"], default="5-12 years")


# ----------------------------------------------------------------- step 2: derived features
BASE_NUM = ["age_years"] + VITAL_COLS
DERIVED_NUM = ["n_missing", "rr_excess", "fever_grade", "resp_distress_score",
               "upper_airway_score", "gi_score", "allergic_score", "symptom_count"]
DERIVED_BIN = ["tachypnea", "hypoxia", "unvaccinated"]


class FeatureDeriver(BaseEstimator, TransformerMixin):
    """Adds clinically meaningful derived features (all NaN-safe).

    derive=False returns the raw columns unchanged (used as the baseline strategy).
    """

    def __init__(self, derive=True):
        self.derive = derive

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if not self.derive:
            return X
        s = X[SYMPTOM_COLS].astype(float)
        s0 = s.fillna(0)
        age = X["age_years"].astype(float)
        rr, temp, spo2 = X["resp_rate"], X["temperature_c"], X["spo2"]

        X["n_missing"] = s.isna().sum(axis=1) + X[VITAL_COLS].isna().sum(axis=1)
        # age-adjusted upper limit of normal breathing rate (breaths/min)
        rr_limit = np.select([age < 1, age < 5], [50, 40], default=30)
        X["rr_excess"] = (rr - rr_limit).clip(lower=0).fillna(0)
        X["tachypnea"] = ((rr - rr_limit) > 0).astype(int)
        X["hypoxia"] = (spo2 < 94).astype(int)
        # fever grade from the measured temperature; falls back to the fever symptom
        grade = pd.cut(temp, [-np.inf, 37.5, 38.5, 39.5, np.inf], labels=False)
        X["fever_grade"] = pd.Series(grade, index=X.index).astype(float).fillna(s0["fever"])
        X["resp_distress_score"] = (s0[["difficulty_breathing", "chest_indrawing", "cyanosis",
                                        "stridor", "wheezing"]].sum(axis=1) + X["tachypnea"] + X["hypoxia"])
        X["upper_airway_score"] = s0[["barking_cough", "stridor", "hoarse_voice", "drooling",
                                      "muffled_voice", "painful_swallowing", "leaning_forward"]].sum(axis=1)
        X["gi_score"] = s0[["vomiting", "diarrhea", "abdominal_pain"]].sum(axis=1)
        X["allergic_score"] = s0[["hives", "facial_swelling", "allergen_exposure"]].sum(axis=1)
        X["symptom_count"] = s0.sum(axis=1)
        X["unvaccinated"] = (X["vaccination_status"] == "none").astype(int)
        X["age_group"] = age_group(age)
        return X


def build_preprocessor(derive=True):
    """Imputation + encoding + scaling.
    * symptoms: missing answer -> 0 (not reported)
    * numeric vitals/age: median imputation, then standardisation
    * categorical: one-hot encoding"""
    parts = [
        ("sym", SimpleImputer(strategy="constant", fill_value=0), SYMPTOM_COLS),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), BASE_NUM),
    ]
    cats = ["sex", "vaccination_status"]
    if derive:
        parts += [("dnum", StandardScaler(), DERIVED_NUM), ("dbin", "passthrough", DERIVED_BIN)]
        cats = cats + ["age_group"]
    parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    return ColumnTransformer(parts, remainder="drop")
