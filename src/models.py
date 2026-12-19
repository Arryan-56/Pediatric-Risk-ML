"""Model zoo: pipelines and hyper-parameter search spaces for the five classical
algorithms compared in the project."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED
from .estimators import OversampleClassifier
from .preprocessing import FeatureDeriver, build_preprocessor

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF)", "KNN"]

# interpretability rating used in the trade-off analysis (1 = black box, 5 = fully transparent)
INTERPRETABILITY = {"Logistic Regression": 5, "Decision Tree": 5, "Random Forest": 3,
                    "SVM (RBF)": 2, "KNN": 2}


def make_classifier(name, class_weight=None, probability=False):
    cw = class_weight
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=3000, class_weight=cw, random_state=SEED)
    if name == "Decision Tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=SEED)
    if name == "Random Forest":
        return RandomForestClassifier(class_weight=cw, random_state=SEED, n_jobs=2)
    if name == "SVM (RBF)":
        return SVC(kernel="rbf", class_weight=cw, probability=probability, random_state=SEED)
    if name == "KNN":  # KNN has no class_weight option
        return KNeighborsClassifier(n_jobs=2)
    raise ValueError(name)


def make_pipeline(name, strategy, probability=False):
    """strategy = dict(derive=bool, imbalance in {'none','class_weight','oversample'})."""
    cw = "balanced" if strategy["imbalance"] == "class_weight" else None
    pipe = Pipeline([
        ("features", FeatureDeriver(derive=strategy["derive"])),
        ("prep", build_preprocessor(strategy["derive"])),
        ("model", make_classifier(name, cw, probability)),
    ])
    if strategy["imbalance"] == "oversample":
        return OversampleClassifier(pipe, ratio=0.7, random_state=SEED)
    return pipe


def prefix(strategy):
    """Parameter-name prefix of the pipeline's 'model' step."""
    return "estimator__model__" if strategy["imbalance"] == "oversample" else "model__"


def search_space(name, strategy):
    p = prefix(strategy)
    spaces = {
        "Logistic Regression": ("grid", {p + "C": [0.01, 0.1, 1, 10, 100]}),
        "Decision Tree": ("grid", {p + "max_depth": [4, 6, 8, 10, 14],
                                   p + "min_samples_leaf": [1, 5, 20],
                                   p + "criterion": ["gini", "entropy"]}),
        "Random Forest": ("random", {p + "n_estimators": [100, 150, 200],
                                     p + "max_depth": [10, 14, 20, None],
                                     p + "min_samples_leaf": [1, 3, 5],
                                     p + "max_features": ["sqrt", 0.3]}),
        "SVM (RBF)": ("random", {p + "C": [0.5, 1, 3, 10, 30],
                                 p + "gamma": ["scale", 0.003, 0.01, 0.03]}),
        "KNN": ("grid", {p + "n_neighbors": [5, 9, 15, 25, 41],
                         p + "weights": ["uniform", "distance"], p + "p": [1, 2]}),
    }
    return spaces[name]
