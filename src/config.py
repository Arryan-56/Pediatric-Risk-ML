"""Central configuration: paths, constants, symptom list and the disease model
used to generate the DDXPlus-style synthetic pediatric dataset.

NOTE: The real DDXPlus dataset could not be downloaded in the build environment,
so a synthetic stand-in with the same kind of fields (age, sex, symptoms,
diagnosis) is generated. No real patient data is used anywhere.
"""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
for _d in (DATA_DIR, MODEL_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "pediatric_synthetic_raw.csv"

# ---------------------------------------------------------------- risk classes
RISK_LEVELS = ["Low", "Moderate", "High"]  # integer codes 0, 1, 2
HIGH_CLASS = 2
MAX_AGE = 12  # client scope: children aged 12 and under

# Client-defined constraints
CONSTRAINTS = {"high_recall": 0.92, "accuracy": 0.85, "latency_s": 2.0}
RECALL_SAFETY_TARGET = 0.94  # validation target, margin above the 0.92 limit

# ------------------------------------------------------------------- symptoms
SYMPTOMS = {
    "fever": "Fever",
    "cough": "Cough",
    "barking_cough": "Barking (seal-like) cough",
    "whooping_fits": "Coughing fits ending in a 'whoop'",
    "post_cough_vomiting": "Vomiting after coughing",
    "wheezing": "Wheezing",
    "stridor": "Noisy breathing when inhaling (stridor)",
    "difficulty_breathing": "Difficulty breathing",
    "chest_indrawing": "Chest indrawing",
    "cyanosis": "Bluish lips or skin",
    "chest_pain": "Chest pain / tightness",
    "runny_nose": "Runny nose",
    "nasal_congestion": "Blocked nose",
    "sneezing": "Sneezing",
    "sore_throat": "Sore throat",
    "drooling": "Drooling",
    "painful_swallowing": "Painful swallowing",
    "muffled_voice": "Muffled voice",
    "hoarse_voice": "Hoarse voice",
    "leaning_forward": "Sitting upright, leaning forward",
    "ear_pain": "Ear pain",
    "ear_tugging": "Tugging at the ear",
    "vomiting": "Vomiting",
    "diarrhea": "Diarrhea",
    "abdominal_pain": "Abdominal pain",
    "painful_urination": "Painful urination",
    "frequent_urination": "Frequent urination",
    "rash": "Skin rash",
    "blister_rash": "Itchy blister-like rash",
    "dry_itchy_skin": "Dry, itchy skin patches",
    "hives": "Hives (raised welts)",
    "facial_swelling": "Swelling of face, lips or tongue",
    "allergen_exposure": "Recent allergen exposure (food, sting, drug)",
    "itchy_eyes": "Itchy eyes",
    "red_eye": "Red eye",
    "eye_discharge": "Eye discharge",
    "headache": "Headache",
    "dizziness": "Dizziness / feeling faint",
    "fatigue": "Unusual tiredness",
    "poor_feeding": "Poor feeding / drinking",
    "irritability": "Irritability / unusual crying",
}
SYMPTOM_COLS = list(SYMPTOMS)
VITAL_COLS = ["temperature_c", "resp_rate", "spo2"]
RAW_FEATURES = ["age_years", "sex", "vaccination_status"] + SYMPTOM_COLS + VITAL_COLS
VACCINATION_LEVELS = ["up_to_date", "partial", "none"]

# -------------------------------------------------------------- disease model
# prior   : relative frequency in the outpatient population
# age     : list of (lo, hi, weight) bands; outside every band weight = 0.15
# vacc    : multiplicative factor by vaccination status (default 1.0)
# sym     : probability of each symptom given the disease (others ~2% noise)
# rr_add  : extra breaths/min; spo2: (mean, sd) override; temp: febrile mean
CONDITIONS = {
    # ---------------- High risk
    "Pneumonia": dict(risk="High", prior=0.048, age=[(0, 5, 1.5), (5, 13, 1.0)],
        vacc={"none": 2.0, "partial": 1.3}, rr_add=13, spo2=(93, 3), temp=39.0,
        sym=dict(fever=.85, cough=.9, difficulty_breathing=.55, chest_indrawing=.4, fatigue=.5,
                 poor_feeding=.3, chest_pain=.15, vomiting=.15, cyanosis=.07, runny_nose=.3, headache=.1)),
    "Bronchiolitis": dict(risk="High", prior=0.038, age=[(0, 2, 3.0)],
        rr_add=12, spo2=(93.5, 3), temp=38.3,
        sym=dict(runny_nose=.85, nasal_congestion=.7, cough=.9, wheezing=.75, difficulty_breathing=.5,
                 chest_indrawing=.35, fever=.5, poor_feeding=.6, irritability=.4)),
    "Croup": dict(risk="High", prior=0.032, age=[(0.5, 5, 3.0)],
        rr_add=7, spo2=(96, 2), temp=38.4,
        sym=dict(barking_cough=.88, stridor=.7, hoarse_voice=.7, fever=.5, runny_nose=.6, cough=.85,
                 difficulty_breathing=.3, nasal_congestion=.4)),
    "Whooping cough": dict(risk="High", prior=0.014, age=[(0, 1, 2.0), (1, 13, 1.0)],
        vacc={"none": 6.0, "partial": 2.0}, rr_add=4, spo2=(96, 2), temp=38.0,
        sym=dict(whooping_fits=.7, post_cough_vomiting=.6, cough=.95, runny_nose=.4, fever=.15,
                 cyanosis=.12, fatigue=.4, poor_feeding=.3)),
    "Epiglottitis": dict(risk="High", prior=0.009, age=[(2, 7, 3.0)],
        vacc={"none": 8.0, "partial": 2.0}, rr_add=6, spo2=(94, 3), temp=39.4,
        sym=dict(fever=.92, sore_throat=.7, drooling=.65, painful_swallowing=.8, muffled_voice=.7,
                 leaning_forward=.6, stridor=.4, difficulty_breathing=.5, irritability=.5, cough=.05)),
    "Anaphylaxis": dict(risk="High", prior=0.010, age=[(0, 13, 1.0)],
        rr_add=8, spo2=(93.5, 4), temp=37.2,
        sym=dict(hives=.8, facial_swelling=.65, wheezing=.5, difficulty_breathing=.7, stridor=.25,
                 vomiting=.5, abdominal_pain=.35, dizziness=.4, allergen_exposure=.75, rash=.5, cyanosis=.1)),
    # ---------------- Moderate risk
    "Acute otitis media": dict(risk="Moderate", prior=0.09, age=[(0.5, 6, 2.0)], temp=38.5,
        sym=dict(ear_pain=.8, ear_tugging=.6, fever=.6, irritability=.5, runny_nose=.5, cough=.3,
                 poor_feeding=.3, vomiting=.1)),
    "Strep throat": dict(risk="Moderate", prior=0.07, age=[(3, 13, 2.0), (0, 3, 0.2)], temp=39.0,
        sym=dict(sore_throat=.9, fever=.8, painful_swallowing=.6, headache=.45, abdominal_pain=.3,
                 rash=.1, vomiting=.2, fatigue=.4, cough=.1)),
    "Asthma exacerbation": dict(risk="Moderate", prior=0.06, age=[(2, 13, 2.0), (0, 2, 0.3)],
        rr_add=7, spo2=(95.5, 2), temp=37.4,
        sym=dict(wheezing=.85, cough=.8, difficulty_breathing=.55, chest_pain=.3, fatigue=.3,
                 allergen_exposure=.25, fever=.08, runny_nose=.2)),
    "Gastroenteritis": dict(risk="Moderate", prior=0.09, age=[(0, 13, 1.0)], temp=38.3,
        sym=dict(vomiting=.8, diarrhea=.85, abdominal_pain=.6, fever=.45, fatigue=.4, poor_feeding=.4,
                 irritability=.3, headache=.1)),
    "Urinary tract infection": dict(risk="Moderate", prior=0.04, age=[(0, 13, 1.0)], temp=38.9,
        sym=dict(fever=.75, painful_urination=.5, frequent_urination=.45, abdominal_pain=.5, vomiting=.3,
                 irritability=.4, poor_feeding=.3)),
    "Influenza": dict(risk="Moderate", prior=0.06, age=[(0, 13, 1.0)], vacc={"none": 1.8}, temp=39.2,
        sym=dict(fever=.95, cough=.8, sore_throat=.5, headache=.6, fatigue=.75, runny_nose=.5,
                 vomiting=.2, abdominal_pain=.15, ear_pain=.1)),
    "Chickenpox": dict(risk="Moderate", prior=0.03, age=[(1, 10, 1.5)], vacc={"none": 5.0, "partial": 2.0}, temp=38.4,
        sym=dict(blister_rash=.95, fever=.6, rash=.6, fatigue=.4, irritability=.3, headache=.2, poor_feeding=.2)),
    "Acute bronchitis": dict(risk="Moderate", prior=0.05, age=[(0, 13, 1.0)], rr_add=2, temp=38.0,
        sym=dict(cough=.95, fever=.35, wheezing=.25, fatigue=.3, runny_nose=.4, chest_pain=.15,
                 sore_throat=.2, difficulty_breathing=.1)),
    # ---------------- Low risk
    "Common cold": dict(risk="Low", prior=0.14, age=[(0, 13, 1.0)], temp=38.0,
        sym=dict(runny_nose=.9, nasal_congestion=.8, sneezing=.7, cough=.6, sore_throat=.35, fever=.25,
                 headache=.15, fatigue=.2, irritability=.15, hoarse_voice=.1)),
    "Allergic rhinitis": dict(risk="Low", prior=0.06, age=[(2, 13, 1.5)], temp=37.2,
        sym=dict(sneezing=.9, runny_nose=.8, itchy_eyes=.7, nasal_congestion=.6, red_eye=.15,
                 allergen_exposure=.5, cough=.2)),
    "Conjunctivitis": dict(risk="Low", prior=0.04, age=[(0, 13, 1.0)], temp=37.8,
        sym=dict(red_eye=.95, eye_discharge=.8, itchy_eyes=.5, fever=.1, runny_nose=.15)),
    "Eczema flare": dict(risk="Low", prior=0.04, age=[(0, 13, 1.0)], temp=37.2,
        sym=dict(dry_itchy_skin=.95, rash=.6, irritability=.2, allergen_exposure=.2)),
    "Mild indigestion": dict(risk="Low", prior=0.04, age=[(0, 13, 1.0)], temp=37.5,
        sym=dict(abdominal_pain=.8, vomiting=.2, poor_feeding=.15, diarrhea=.1)),
    "Tension headache": dict(risk="Low", prior=0.025, age=[(5, 13, 3.0), (0, 3, 0.05)], temp=37.2,
        sym=dict(headache=.95, fatigue=.3, dizziness=.2)),
    "Viral pharyngitis": dict(risk="Low", prior=0.05, age=[(0, 13, 1.0)], temp=38.0,
        sym=dict(sore_throat=.85, fever=.35, cough=.35, runny_nose=.3, painful_swallowing=.35,
                 headache=.2, fatigue=.2)),
}
RISK_MAP = {name: spec["risk"] for name, spec in CONDITIONS.items()}

for _name, _spec in CONDITIONS.items():  # guard against typos in symptom keys
    assert set(_spec["sym"]) <= set(SYMPTOMS), (_name, set(_spec["sym"]) - set(SYMPTOMS))
