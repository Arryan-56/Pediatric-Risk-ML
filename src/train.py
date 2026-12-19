"""End-to-end experiment: data -> preprocessing comparison -> tuning -> evaluation
-> model selection -> interpretability -> bias analysis -> saved artefacts.

Run from the project root:  python run_all.py
"""
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import make_scorer, recall_score, f1_score, accuracy_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)

from . import bias, explain
from .config import (CONSTRAINTS, FIG_DIR, HIGH_CLASS, MODEL_DIR, RECALL_SAFETY_TARGET, RESULTS_DIR,
                     RISK_LEVELS, SEED, SYMPTOMS)
from .data_generation import load_or_create
from .estimators import ThresholdedClassifier, decide
from .evaluate import check_constraints, compute_metrics, measure_latency, plot_confusion
from .models import INTERPRETABILITY, MODEL_NAMES, make_pipeline, prefix, search_space
from .preprocessing import age_group, prepare_dataset, split_data

warnings.filterwarnings("ignore")
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
HIGH_RECALL_SCORER = make_scorer(recall_score, labels=[HIGH_CLASS], average="macro", zero_division=0)
COLORS = {"Low": "#4c9f70", "Moderate": "#e0a030", "High": "#c0392b"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fig_save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ helpers
def tune_threshold(proba_val, y_val, target=RECALL_SAFETY_TARGET):
    """Pick the High-risk threshold on the VALIDATION set: among thresholds that reach
    the recall target, take the one with the best macro-F1 (ties -> larger threshold)."""
    grid = np.round(np.arange(0.05, 0.71, 0.01), 2)
    rows = []
    for t in grid:
        pred = decide(proba_val, t)
        rows.append((t, recall_score(y_val, pred, labels=[HIGH_CLASS], average="macro"),
                     f1_score(y_val, pred, average="macro")))
    ok = [r for r in rows if r[1] >= target]
    best = max(ok, key=lambda r: (round(r[2], 4), r[0])) if ok else max(rows, key=lambda r: (r[1], r[0]))
    return float(best[0])


def fit_search(name, strategy, X_tr, y_tr):
    """5-fold CV grid / random search (macro-F1). SVM is tuned on a stratified
    5000-row subsample to keep CPU time reasonable, then refitted on all data."""
    kind, space = search_space(name, strategy)
    pipe = make_pipeline(name, strategy)
    n_jobs = 1 if name == "Random Forest" else 2
    if kind == "grid":
        search = GridSearchCV(pipe, space, scoring="f1_macro", cv=CV, n_jobs=n_jobs, refit=True)
    else:
        n_iter = 6
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring="f1_macro", cv=CV,
                                    n_jobs=n_jobs, refit=True, random_state=SEED)
    Xs, ys = X_tr, y_tr
    if name == "SVM (RBF)":
        Xs, _, ys, _ = train_test_split(X_tr, y_tr, train_size=4000, stratify=y_tr, random_state=SEED)
    t0 = time.perf_counter()
    search.fit(Xs, ys)
    best_params = search.best_params_
    best_idx = search.best_index_
    cvres = {"cv_f1_mean": float(search.cv_results_["mean_test_score"][best_idx]),
             "cv_f1_sd": float(search.cv_results_["std_test_score"][best_idx]),
             "n_candidates": int(len(search.cv_results_["params"]))}
    # final estimator with probabilities, fitted on the full training split
    final = make_pipeline(name, strategy, probability=True)
    final.set_params(**best_params)
    t1 = time.perf_counter()
    final.fit(X_tr, y_tr)
    return final, {k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in
                   {kk.replace("estimator__", "").replace("model__", ""): vv
                    for kk, vv in best_params.items()}.items()}, cvres, {
        "tuning_s": time.perf_counter() - t0 - (time.perf_counter() - t1),
        "fit_s": time.perf_counter() - t1}


def main():
    t_start = time.perf_counter()
    summary = {}

    # =============================================================== 1. data
    log("Loading data")
    raw = load_or_create(30000)
    X, y, info, df = prepare_dataset(raw)
    X_tr, y_tr, X_va, y_va, X_te, y_te = split_data(X, y)
    summary["data"] = {
        **info, "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te),
        "class_counts_all": {RISK_LEVELS[i]: int((y == i).sum()) for i in range(3)},
        "class_share_all": {RISK_LEVELS[i]: float((y == i).mean()) for i in range(3)},
        "class_counts_train": {RISK_LEVELS[i]: int((y_tr == i).sum()) for i in range(3)},
        "missing_symptom_rate": float(X[list(SYMPTOMS)].isna().mean().mean()),
        "missing_vital_rate": {c: float(X[c].isna().mean()) for c in ["temperature_c", "resp_rate", "spo2"]},
        "n_diseases": int(df["pathology"].nunique()), "n_symptoms": len(SYMPTOMS),
        "age_group_share": pd.Series(age_group(X["age_years"])).value_counts(normalize=True).round(4).to_dict(),
        "sex_share": X["sex"].value_counts(normalize=True).round(4).to_dict(),
        "pathology_by_risk": {r: sorted(df.loc[df.risk_category == r, "pathology"].unique().tolist()) for r in RISK_LEVELS},
    }
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    cnt = df["risk_category"].value_counts().reindex(RISK_LEVELS)
    ax.bar(cnt.index, cnt.values, color=[COLORS[r] for r in cnt.index])
    for i, v in enumerate(cnt.values):
        ax.text(i, v, f"{v}\n({v / cnt.sum():.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, cnt.max() * 1.22)
    ax.set_ylabel("Patients")
    ax.set_title("Risk-category distribution (age <= 12)")
    fig_save(fig, "class_distribution.png")

    # ============================================= 2. preprocessing strategies
    log("Comparing preprocessing strategies")
    strategies = {
        "S1: raw features, no imbalance handling": dict(derive=False, imbalance="none"),
        "S2: + derived features": dict(derive=True, imbalance="none"),
        "S3: + derived + class weights": dict(derive=True, imbalance="class_weight"),
        "S4: + derived + oversampling": dict(derive=True, imbalance="oversample"),
    }
    rows = []
    for sname, strat in strategies.items():
        for mname in ("Logistic Regression", "Random Forest"):
            m = make_pipeline(mname, strat)
            m.fit(X_tr, y_tr)
            pr = m.predict(X_va)
            rows.append({"strategy": sname, "model": mname,
                         "val_accuracy": accuracy_score(y_va, pr),
                         "val_high_recall": recall_score(y_va, pr, labels=[HIGH_CLASS], average="macro"),
                         "val_macro_f1": f1_score(y_va, pr, average="macro")})
    strat_df = pd.DataFrame(rows)
    strat_df.to_csv(RESULTS_DIR / "preprocessing_strategies.csv", index=False)
    agg = strat_df.groupby("strategy")[["val_accuracy", "val_high_recall", "val_macro_f1"]].mean()
    agg["score"] = 0.5 * agg["val_high_recall"] + 0.5 * agg["val_macro_f1"]
    best_name = agg["score"].idxmax()
    best_strategy = strategies[best_name]
    summary["preprocessing"] = {"table": strat_df.round(4).to_dict("records"),
                                "mean_by_strategy": agg.round(4).reset_index().to_dict("records"),
                                "selected": best_name, "selected_config": best_strategy}
    log(f"Selected preprocessing: {best_name}")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.38
    xs = np.arange(len(agg))
    ax.bar(xs - w / 2, agg["val_high_recall"], w, label="High-risk recall", color="#c0392b")
    ax.bar(xs + w / 2, agg["val_macro_f1"], w, label="Macro F1", color="#2c6fbb")
    ax.set_xticks(xs, [s.split(":")[0] for s in agg.index])
    ax.set_ylim(0.7, 1.0)
    ax.set_ylabel("Validation score (mean of LR and RF)")
    ax.legend(loc="lower right")
    ax.set_title("Preprocessing strategies compared")
    fig_save(fig, "preprocessing_comparison.png")

    # ========================================== 3. tune + evaluate every model
    results, fitted = {}, {}
    ref_rows = X_te.sample(200, random_state=SEED).reset_index(drop=True)
    for name in MODEL_NAMES:
        log(f"Tuning {name}")
        est, best_params, cvres, times = fit_search(name, best_strategy, X_tr, y_tr)
        proba_va, proba_te = est.predict_proba(X_va), est.predict_proba(X_te)
        thr = tune_threshold(proba_va, y_va)
        thr_clf = ThresholdedClassifier(est, threshold=thr)
        thr_clf.estimator_, thr_clf.classes_ = est, est.classes_
        lat = measure_latency(lambda r: (thr_clf.predict_proba(r), thr_clf.predict(r)), ref_rows, n=100)
        val_m = compute_metrics(y_va, decide(proba_va, thr))
        test_default = compute_metrics(y_te, proba_te.argmax(axis=1))
        test_m = compute_metrics(y_te, decide(proba_te, thr))
        # 5-fold CV of the full thresholded model (SVM: 6000-row subsample for CPU time)
        Xc, yc = X_tr, y_tr
        if name == "SVM (RBF)":
            Xc, _, yc, _ = train_test_split(X_tr, y_tr, train_size=6000, stratify=y_tr, random_state=SEED)
        cv_out = cross_validate(ThresholdedClassifier(clone(est), threshold=thr), Xc, yc, cv=CV,
                                scoring={"accuracy": "accuracy", "high_recall": HIGH_RECALL_SCORER,
                                         "macro_f1": "f1_macro"}, n_jobs=1)
        cvs = {k: [float(cv_out[f"test_{k}"].mean()), float(cv_out[f"test_{k}"].std())]
               for k in ("accuracy", "high_recall", "macro_f1")}
        results[name] = {
            "best_params": best_params, "search": cvres, "times": times, "threshold": thr,
            "latency": lat, "val": val_m, "test_default_rule": test_default, "test": test_m,
            "cv5": cvs, "interpretability": INTERPRETABILITY[name],
            "constraints_val": check_constraints(val_m["accuracy"], val_m["high_recall"], lat["p95_s"]),
            "constraints_test": check_constraints(test_m["accuracy"], test_m["high_recall"], lat["p95_s"]),
        }
        fitted[name] = (est, thr, proba_va, proba_te)
        plot_confusion(test_m["confusion_matrix"], f"{name} (test)", FIG_DIR / f"cm_{name.split()[0].lower()}.png")
        log(f"  {name}: test acc={test_m['accuracy']:.3f} highR={test_m['high_recall']:.3f} "
            f"(argmax highR={test_default['high_recall']:.3f}) thr={thr} lat={lat['p95_s'] * 1000:.0f}ms")
    summary["models"] = results

    # grid of confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, name in zip(axes.ravel(), MODEL_NAMES):
        cm = np.array(results[name]["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), RISK_LEVELS)
        ax.set_yticks(range(3), RISK_LEVELS)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    axes.ravel()[-1].axis("off")
    fig_save(fig, "confusion_matrices_all.png")

    # comparison chart
    fig, ax = plt.subplots(figsize=(8, 3.8))
    xs = np.arange(len(MODEL_NAMES))
    w = 0.26
    for k, (key, lab, col) in enumerate([("accuracy", "Accuracy", "#2c6fbb"),
                                         ("high_recall", "High-risk recall", "#c0392b"),
                                         ("macro_f1", "Macro F1", "#4c9f70")]):
        ax.bar(xs + (k - 1) * w, [results[m]["test"][key] for m in MODEL_NAMES], w, label=lab, color=col)
    ax.axhline(0.92, color="#c0392b", ls="--", lw=1)
    ax.axhline(0.85, color="#2c6fbb", ls="--", lw=1)
    ax.set_xticks(xs, [m.replace(" (RBF)", "") for m in MODEL_NAMES])
    ax.set_ylim(0.7, 1.0)
    ax.set_title("Test-set performance (dashed: 92% recall and 85% accuracy limits)")
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    fig_save(fig, "model_comparison.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    ax.barh([m.replace(" (RBF)", "") for m in MODEL_NAMES], [results[m]["latency"]["p95_s"] * 1000 for m in MODEL_NAMES],
            color="#2c6fbb")
    ax.set_xlabel("95th-percentile prediction time (ms), log scale")
    ax.set_xscale("log")
    ax.axvline(2000, color="#c0392b", ls="--")
    ax.text(2000, -0.45, " 2 s limit", color="#c0392b", fontsize=8)
    ax.set_title("Single-patient prediction latency")
    fig_save(fig, "latency.png")

    # =============================================== 4. model selection (validation)
    cands = [m for m in MODEL_NAMES if all(results[m]["constraints_val"].values())]
    if cands:
        top = max(results[m]["val"]["macro_f1"] for m in cands)
        near = [m for m in cands if top - results[m]["val"]["macro_f1"] <= 0.005]
        final_name = max(near, key=lambda m: (results[m]["interpretability"], results[m]["val"]["macro_f1"]))
        rule = ("Among models meeting all three constraints on the validation split, choose the highest "
                "macro-F1; if several are within 0.5 points, prefer the more interpretable model.")
    else:
        final_name = max(MODEL_NAMES, key=lambda m: results[m]["val"]["high_recall"])
        rule = "No model met every constraint on validation; chose the highest High-risk recall."
    summary["selection"] = {"rule": rule, "candidates_meeting_constraints": cands, "final_model": final_name}
    log(f"Final model: {final_name}")
    est, thr, proba_va, proba_te = fitted[final_name]
    final = ThresholdedClassifier(est, threshold=thr)
    final.estimator_, final.classes_ = est, est.classes_
    pred_te = final.predict(X_te)

    # ======================================================= 5. interpretability
    log("Interpretability")
    imp = explain.global_importance(final, X_va, y_va)
    imp.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top["label"], top["importance"], xerr=top["std"], color="#2c6fbb")
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled")
    ax.set_title(f"Top 15 features - {final_name}")
    fig_save(fig, "feature_importance.png")
    summary["importance_top15"] = imp.head(15).round(4).to_dict("records")

    examples = []
    for cls in (2, 1, 0):
        idx = np.where((np.asarray(y_te) == cls) & (pred_te == cls))[0][3]
        row = X_te.iloc[[idx]]
        expl = explain.local_explanation(final, row, cls, X_va, top_k=3)
        pr = final.predict_proba(row)[0]
        present = [SYMPTOMS[s] for s in SYMPTOMS if row.iloc[0][s] == 1]
        examples.append({"actual": RISK_LEVELS[cls], "predicted": RISK_LEVELS[cls], "age": float(row["age_years"].iloc[0]),
                         "symptoms": present, "probabilities": {r: float(p) for r, p in zip(RISK_LEVELS, pr)},
                         "explanation": expl})
    summary["local_examples"] = examples

    # ================================================================ 6. bias
    log("Bias analysis")
    base_tab = pd.concat([bias.group_table(X_te, y_te, pred_te, "sex"),
                          bias.group_table(X_te, y_te, pred_te, "age_group")])
    base_gaps = bias.gap_summary(base_tab)
    base_tab.to_csv(RESULTS_DIR / "bias_baseline.csv", index=False)
    summary["bias"] = {"baseline_table": base_tab.round(4).to_dict("records"),
                       "baseline_gaps": base_gaps.round(4).to_dict("records")}

    def variant_summary(pred, label):
        tab = pd.concat([bias.group_table(X_te, y_te, pred, "sex"), bias.group_table(X_te, y_te, pred, "age_group")])
        gaps = bias.gap_summary(tab)
        m = compute_metrics(y_te, pred)
        return {"label": label, "table": tab.round(4).to_dict("records"), "gaps": gaps.round(4).to_dict("records"),
                "accuracy": m["accuracy"], "high_recall": m["high_recall"], "macro_f1": m["macro_f1"],
                "max_high_recall_gap": float(gaps[(gaps.metric == "high_recall")]["gap"].max())}

    summary["bias"]["baseline"] = variant_summary(pred_te, "Baseline (no mitigation)")

    # Mitigation A: balance age groups in training data, refit, re-tune threshold on validation
    log("  mitigation A (age-group balancing)")
    Xb, yb = bias.balance_age_groups(X_tr, y_tr)
    est_a = clone(est)
    est_a.fit(Xb, yb)
    pv_a, pt_a = est_a.predict_proba(X_va), est_a.predict_proba(X_te)
    thr_a = tune_threshold(pv_a, y_va)
    var_a = variant_summary(decide(pt_a, thr_a), "A: age-group balanced training")
    var_a["threshold"] = thr_a
    summary["bias"]["mitigation_A"] = var_a

    # Mitigation B: age-group-specific High-risk thresholds (validation-tuned)
    log("  mitigation B (group thresholds)")
    gthr = bias.group_thresholds(proba_va, y_va, X_va, thr)
    thr_vec = np.array([gthr[g] for g in age_group(X_te["age_years"])])
    var_b = variant_summary(decide(proba_te, thr_vec), "B: age-group-specific High-risk thresholds (lowered only where recall < target)")
    var_b["thresholds"] = gthr
    summary["bias"]["mitigation_B"] = var_b

    fig, ax = plt.subplots(figsize=(8, 3.8))
    groups = ["F", "M", "<1 year", "1-4 years", "5-12 years"]
    xs = np.arange(len(groups))
    for k, (v, col) in enumerate([("baseline", "#7f8c8d"), ("mitigation_A", "#2c6fbb"), ("mitigation_B", "#4c9f70")]):
        tab = pd.DataFrame(summary["bias"][v]["table"]).set_index("group")
        ax.bar(xs + (k - 1) * 0.26, [tab.loc[g, "high_recall"] for g in groups], 0.26,
               label=summary["bias"][v]["label"].split(":")[0] if v != "baseline" else "Baseline", color=col)
    ax.axhline(0.92, color="#c0392b", ls="--", lw=1)
    ax.set_xticks(xs, groups)
    ax.set_ylim(0.7, 1.0)
    ax.set_ylabel("High-risk recall (test)")
    ax.set_title("High-risk recall by group: baseline vs mitigations")
    ax.legend(loc="lower right", fontsize=8)
    fig_save(fig, "bias_high_recall.png")

    # ============================================== 7. save deployable artefacts
    ref = X_va.sample(500, random_state=SEED)
    ref.to_csv(MODEL_DIR / "reference_sample.csv", index=False)
    joblib.dump(final, MODEL_DIR / "final_model.joblib", compress=3)
    meta = {"model": final_name, "threshold": thr, "constraints": CONSTRAINTS,
            "test": results[final_name]["test"], "latency": results[final_name]["latency"],
            "trained_on": "synthetic DDXPlus-style dataset (no real patient data)"}
    with open(MODEL_DIR / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    # end-to-end latency of the app path (prediction + explanation)
    from .predict import RiskPredictor
    rp = RiskPredictor()
    lat_app = measure_latency(lambda r: rp.predict(r), ref_rows, n=60)
    summary["final_app_latency"] = lat_app
    summary["runtime_minutes"] = (time.perf_counter() - t_start) / 60
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    pd.DataFrame([{"model": m, **{k: results[m]["test"][k] for k in ("accuracy", "macro_f1", "high_recall", "high_precision", "high_f1")},
                   "threshold": results[m]["threshold"], "p95_latency_ms": results[m]["latency"]["p95_s"] * 1000}
                  for m in MODEL_NAMES]).round(4).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    log(f"Done in {summary['runtime_minutes']:.1f} min; end-to-end app latency p95 = {lat_app['p95_s'] * 1000:.0f} ms")


if __name__ == "__main__":
    main()
