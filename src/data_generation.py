"""Generate a DDXPlus-style synthetic pediatric outpatient dataset.

Each row is one patient: age, sex, vaccination status, 40 symptom flags, three
vital signs and the true diagnosis. Realistic data problems are built in so the
preprocessing and bias steps have real work to do:
  * walk-in patients (70%) have more missing symptom answers and vitals
  * infants (< 1 year) present less typically (under-reported symptoms)
  * a few percent of patients present atypically (blend of two diseases)
  * the age range reaches 17, so the "age <= 12" filter is meaningful
"""
import numpy as np
import pandas as pd

from .config import (CONDITIONS, DATA_FILE, SEED, SYMPTOM_COLS, VACCINATION_LEVELS)


def _condition_weights(age, vacc, names):
    """Probability of each disease for every patient (rows) given age and vaccination."""
    w = np.zeros((len(age), len(names)))
    for j, name in enumerate(names):
        spec = CONDITIONS[name]
        age_w = np.full(len(age), 0.15)
        # later bands override earlier ones only where not yet matched
        matched = np.zeros(len(age), dtype=bool)
        for lo, hi, weight in spec["age"]:
            m = (age >= lo) & (age < hi) & ~matched
            age_w[m] = weight
            matched |= m
        vacc_w = np.array([spec.get("vacc", {}).get(v, 1.0) for v in vacc])
        w[:, j] = spec["prior"] * age_w * vacc_w
    return w / w.sum(axis=1, keepdims=True)


def generate_raw(n=30000, seed=SEED):
    rng = np.random.default_rng(seed)
    names = list(CONDITIONS)

    # --- demographics
    band = rng.choice(4, size=n, p=[0.14, 0.34, 0.42, 0.10])
    lo = np.array([0, 1, 5, 13])[band]
    hi = np.array([1, 5, 13, 18])[band]
    age = np.round(rng.uniform(lo, hi), 2)
    sex = rng.choice(["M", "F"], size=n, p=[0.52, 0.48])
    p_partial = np.where(age < 2, 0.35, 0.15)
    p_none = np.full(n, 0.07)
    u = rng.random(n)
    vacc = np.where(u < p_none, "none", np.where(u < p_none + p_partial, "partial", "up_to_date"))

    # --- diagnosis
    probs = _condition_weights(age, vacc, names)
    cum = probs.cumsum(axis=1)
    cond_idx = (rng.random(n)[:, None] > cum).sum(axis=1).clip(max=len(names) - 1)

    # --- symptom probability matrix (conditions x symptoms)
    P = np.full((len(names), len(SYMPTOM_COLS)), 0.02)
    for j, name in enumerate(names):
        for s, p in CONDITIONS[name]["sym"].items():
            P[j, SYMPTOM_COLS.index(s)] = p
    row_p = P[cond_idx].copy()

    # atypical presentations: 6% of patients blend their profile with another disease
    atyp = rng.random(n) < 0.06
    other = rng.integers(0, len(names), size=n)
    row_p[atyp] = 0.5 * row_p[atyp] + 0.5 * P[other[atyp]]
    # infants under-report / present less typically
    infant = age < 1
    row_p[infant] = np.where(row_p[infant] > 0.1, row_p[infant] * 0.8, row_p[infant])

    sym = (rng.random(row_p.shape) < row_p).astype(float)

    # --- vital signs
    fever_col = SYMPTOM_COLS.index("fever")
    febrile = sym[:, fever_col] == 1
    temp_mu = np.array([CONDITIONS[names[c]].get("temp", 38.5) for c in cond_idx])
    temp = np.where(febrile, rng.normal(temp_mu, 0.55), rng.normal(36.9, 0.3))
    base_rr = np.interp(age, [0, 1, 5, 12, 18], [40, 30, 22, 18, 16])
    rr_add = np.array([CONDITIONS[names[c]].get("rr_add", 0) for c in cond_idx])
    rr = base_rr + rng.normal(0, 3.5, n) + rr_add * rng.uniform(0.4, 1.2, n)
    spo2_mu = np.array([CONDITIONS[names[c]].get("spo2", (98.3, 0.8))[0] for c in cond_idx])
    spo2_sd = np.array([CONDITIONS[names[c]].get("spo2", (98.3, 0.8))[1] for c in cond_idx])
    spo2 = np.clip(rng.normal(spo2_mu, spo2_sd), 70, 100)

    # --- missing values (walk-ins report less, vitals often not taken yet)
    walk_in = rng.random(n) < 0.70
    sym_miss = rng.random(sym.shape) < np.where(walk_in, 0.08, 0.02)[:, None]
    sym[sym_miss] = np.nan
    vit = np.column_stack([temp, rr, spo2])
    vit_miss = rng.random(vit.shape) < np.where(walk_in, 0.30, 0.05)[:, None]
    vit[vit_miss] = np.nan

    df = pd.DataFrame(sym, columns=SYMPTOM_COLS)
    df.insert(0, "vaccination_status", vacc)
    df.insert(0, "sex", sex)
    df.insert(0, "age_years", age)
    df["temperature_c"] = np.round(vit[:, 0], 1)
    df["resp_rate"] = np.round(vit[:, 1])
    df["spo2"] = np.round(vit[:, 2])
    df["pathology"] = [names[c] for c in cond_idx]
    df.insert(0, "patient_id", np.arange(1, n + 1))
    return df


def load_or_create(n=30000, force=False):
    if DATA_FILE.exists() and not force:
        return pd.read_csv(DATA_FILE)
    df = generate_raw(n)
    df.to_csv(DATA_FILE, index=False)
    return df
