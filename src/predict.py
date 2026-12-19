"""Inference service used by the Streamlit app (and usable from scripts)."""
import json
import time

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR, RAW_FEATURES, RISK_LEVELS, SYMPTOM_COLS, VITAL_COLS
from .explain import local_explanation


class RiskPredictor:
    def __init__(self, model_path=MODEL_DIR / "final_model.joblib", meta_path=MODEL_DIR / "model_meta.json"):
        self.model = joblib.load(model_path)
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.reference = pd.read_csv(MODEL_DIR / "reference_sample.csv")

    def make_row(self, age_years, sex, vaccination_status, symptoms, temperature_c=None,
                 resp_rate=None, spo2=None):
        """Build the 1-row input. Symptoms not ticked are recorded as absent (0);
        vitals left unknown are missing values (imputed by the pipeline)."""
        data = {"age_years": float(age_years), "sex": sex, "vaccination_status": vaccination_status}
        for s in SYMPTOM_COLS:
            data[s] = 1.0 if s in symptoms else 0.0
        data.update(temperature_c=temperature_c if temperature_c is not None else np.nan,
                    resp_rate=resp_rate if resp_rate is not None else np.nan,
                    spo2=spo2 if spo2 is not None else np.nan)
        return pd.DataFrame([data])[RAW_FEATURES]

    def predict(self, row: pd.DataFrame):
        t0 = time.perf_counter()
        proba = self.model.predict_proba(row)[0]
        pred = int(self.model.predict(row)[0])
        explanation = local_explanation(self.model, row, pred, self.reference, top_k=3)
        return {"risk": RISK_LEVELS[pred], "class_index": pred,
                "probabilities": {r: float(p) for r, p in zip(RISK_LEVELS, proba)},
                "confidence": float(proba[pred]), "explanation": explanation,
                "latency_s": time.perf_counter() - t0}
