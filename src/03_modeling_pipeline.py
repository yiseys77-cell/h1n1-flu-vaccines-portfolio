"""
Phase 3: Predictive Classification Modeling (H1N1 & Seasonal Flu Vaccines)
- Two dedicated binary classification pipelines (preventing cross-target leakage)
- 80/20 stratified train/test split BEFORE any preprocessing fit
- 5-fold stratified CV on training set
- Compares Dummy, Logistic Regression, Balanced LR, Random Forest, Gradient Boosting, HistGradientBoosting
- Evaluates ROC-AUC, PR-AUC (Average Precision), Brier score, Log Loss, Precision/Recall/F1
- Bootstrap 95% CIs on test ROC-AUC and PR-AUC
- Out-of-fold threshold tuning (zero test leakage)
- Calibration curves, odds ratios, permutation importance, and slice-based error analysis
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "H1N1_Flu_Vaccines.csv"
FIG_DIR = ROOT / "outputs" / "figures"
METRICS_JSON = ROOT / "outputs" / "metrics" / "phase3_modeling.json"
PRED_CSV = ROOT / "data" / "processed" / "bi_exports" / "model_predictions_test.csv"

C_H1N1 = "#0F4C5C"
C_SEAS = "#D97706"
C_BOTH = "#2A9D8F"
C_ALERT = "#C2410C"
C_SLATE = "#64748B"

sns.set_theme(style="whitegrid", font_scale=0.92)
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)

NUMERIC_COUNT_COLS = [
    "household_adults",
    "household_children",
    "behavioral_index_row",
    "missing_count_row",
]

BINARY_CLINICAL_BEH_COLS = [
    "behavioral_antiviral_meds",
    "behavioral_avoidance",
    "behavioral_face_mask",
    "behavioral_wash_hands",
    "behavioral_large_gatherings",
    "behavioral_outside_home",
    "behavioral_touch_face",
    "doctor_recc_h1n1",
    "doctor_recc_seasonal",
    "chronic_med_condition",
    "child_under_6_months",
    "health_worker",
    "health_insurance",
    "high_risk_flag",
]

# Ordinal ratings where 3 = "Don't know" on opinion_* items!
# We will compare ordinal vs one-hot in CV and use one-hot to capture non-monotonicity cleanly.
OPINION_COLS = [
    "h1n1_concern",
    "h1n1_knowledge",
    "opinion_h1n1_vacc_effective",
    "opinion_h1n1_risk",
    "opinion_h1n1_sick_from_vacc",
    "opinion_seas_vacc_effective",
    "opinion_seas_risk",
    "opinion_seas_sick_from_vacc",
]

NOMINAL_COLS = [
    "age_group",
    "education",
    "race",
    "sex",
    "income_poverty",
    "marital_status",
    "rent_or_own",
    "employment_status",
    "hhs_geo_region",
    "census_msa",
    "employment_industry",
    "employment_occupation",
]


def engineer_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless row-wise feature engineering (zero train/test leakage)."""
    out = df.copy()
    beh_cols = [c for c in BINARY_CLINICAL_BEH_COLS if c.startswith("behavioral_")]
    out["behavioral_index_row"] = out[beh_cols].sum(axis=1, min_count=1)
    out["high_risk_flag"] = (
        (out["chronic_med_condition"] == 1) | (out["child_under_6_months"] == 1)
    ).astype(float)
    feature_cols = [c for c in df.columns if c not in ("respondent_id", "h1n1_vaccine", "seasonal_vaccine")]
    out["missing_count_row"] = out[feature_cols].isna().sum(axis=1).astype(float)
    # Standardize census_msa typo/whitespace
    out["census_msa"] = out["census_msa"].replace(
        {
            "MSA, Not Principle  City": "MSA, Not Principal City",
            "MSA, Principle City": "MSA, Principal City",
        }
    )
    # Cast opinion ratings to string categories preserving 'Missing' explicitly
    for c in OPINION_COLS:
        out[c] = out[c].apply(lambda x: "Missing" if pd.isna(x) else str(int(x)))
    for c in NOMINAL_COLS:
        out[c] = out[c].fillna("Unknown / Not Applicable" if "employment_" in c else "Unknown / Not Reported").astype(str)
    return out


def build_preprocessor(opinion_mode: str = "onehot", dense_output: bool = False) -> ColumnTransformer:
    """Leakage-free ColumnTransformer."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    bin_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
        ]
    )
    if opinion_mode == "onehot":
        cat_cols = OPINION_COLS + NOMINAL_COLS
        transformers = [
            ("num", num_pipe, NUMERIC_COUNT_COLS),
            ("bin", bin_pipe, BINARY_CLINICAL_BEH_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output, min_frequency=20), cat_cols),
        ]
    else:
        # Numeric ordinal fallback (for ablation comparison only)
        ord_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers = [
            ("num", num_pipe, NUMERIC_COUNT_COLS),
            ("bin", bin_pipe, BINARY_CLINICAL_BEH_COLS),
            ("ord", ord_pipe, OPINION_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output, min_frequency=20), NOMINAL_COLS),
        ]
    return ColumnTransformer(transformers=transformers, remainder="drop")


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric_fn, n_boot: int = 800, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric_fn(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def find_best_f1_threshold(y_true: np.ndarray, y_oof_prob: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, y_oof_prob)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    best_idx = int(np.argmax(f1s))
    return float(thr[best_idx])


def run_target_pipeline(raw_df: pd.DataFrame, target: str) -> tuple[dict, dict]:
    print(f"\n================ Modeling Target: {target} ================")
    df_eng = engineer_row_features(raw_df)
    feature_cols = NUMERIC_COUNT_COLS + BINARY_CLINICAL_BEH_COLS + OPINION_COLS + NOMINAL_COLS

    # Strict: exclude BOTH targets and respondent_id from features!
    X = df_eng[feature_cols].copy()
    y = df_eng[target].astype(int).to_numpy()
    raw_idx = df_eng.index.to_numpy()

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, raw_idx, test_size=0.20, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Also compute ablation in a single 5-fold CV pass per mode
    ablation = {}
    for mode in ["ordinal", "onehot"]:
        X_ab = raw_df.copy()
        X_ab["behavioral_index_row"] = X_ab[[c for c in BINARY_CLINICAL_BEH_COLS if c.startswith("behavioral_")]].sum(axis=1, min_count=1)
        X_ab["high_risk_flag"] = ((X_ab["chronic_med_condition"] == 1) | (X_ab["child_under_6_months"] == 1)).astype(float)
        feat_raw = [c for c in raw_df.columns if c not in ("respondent_id", "h1n1_vaccine", "seasonal_vaccine")]
        X_ab["missing_count_row"] = X_ab[feat_raw].isna().sum(axis=1).astype(float)
        X_ab["census_msa"] = X_ab["census_msa"].replace({"MSA, Not Principle  City": "MSA, Not Principal City", "MSA, Principle City": "MSA, Principal City"})
        for c in NOMINAL_COLS:
            X_ab[c] = X_ab[c].fillna("Unknown / Not Applicable" if "employment_" in c else "Unknown / Not Reported").astype(str)
        if mode == "onehot":
            for c in OPINION_COLS:
                X_ab[c] = X_ab[c].apply(lambda v: "Missing" if pd.isna(v) else str(int(v)))
        pipe_ab = Pipeline([("prep", build_preprocessor(opinion_mode=mode)), ("clf", LogisticRegression(max_iter=2000, C=1.0))])
        oof_ab = cross_val_predict(pipe_ab, X_ab.loc[idx_train, feature_cols], y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        ablation[mode] = {
            "cv_roc_auc_mean": round(float(roc_auc_score(y_train, oof_ab)), 4),
            "cv_pr_auc_mean": round(float(average_precision_score(y_train, oof_ab)), 4),
        }
    print(f"Opinion encoding ablation (LR 5-fold CV): {ablation}")

    # Candidate models
    models = {
        "Dummy (Majority)": (DummyClassifier(strategy="most_frequent"), False),
        "Logistic Regression": (LogisticRegression(max_iter=2000, C=0.5), False),
        "LR (Balanced)": (LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"), False),
        "Random Forest": (RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1), False),
        "Gradient Boosting": (GradientBoostingClassifier(n_estimators=100, learning_rate=0.07, max_depth=3, subsample=0.75, random_state=42), False),
        "HistGradientBoosting": (HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=5, l2_regularization=1.5, random_state=42), True),
    }

    results_list = []
    fitted_pipes = {}
    test_probs = {}

    for name, (clf, needs_dense) in models.items():
        t0 = time.perf_counter()
        pipe = Pipeline([("prep", build_preprocessor(opinion_mode="onehot", dense_output=needs_dense)), ("clf", clf)])

        if name == "Dummy (Majority)":
            pipe.fit(X_train, y_train)
            train_time = time.perf_counter() - t0
            y_prob = pipe.predict_proba(X_test)[:, 1]
            y_pred_50 = pipe.predict(X_test)
            rec_entry = {
                "model": name,
                "cv_roc_auc_mean": 0.5,
                "cv_roc_auc_std": 0.0,
                "cv_pr_auc_mean": round(float(y_train.mean()), 4),
                "test_roc_auc": 0.5,
                "test_roc_auc_ci95": [0.5, 0.5],
                "test_pr_auc": round(float(y_test.mean()), 4),
                "test_pr_auc_ci95": [round(float(y_test.mean()), 4), round(float(y_test.mean()), 4)],
                "test_accuracy_050": round(float((y_pred_50 == y_test).mean()), 4),
                "test_precision_050": 0.0,
                "test_recall_050": 0.0,
                "test_f1_050": 0.0,
                "tuned_threshold": 0.5,
                "test_precision_tuned": 0.0,
                "test_recall_tuned": 0.0,
                "test_f1_tuned": 0.0,
                "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
                "log_loss": round(float(log_loss(y_test, y_prob)), 4),
                "train_time_s": round(float(train_time), 2),
            }
            results_list.append(rec_entry)
            test_probs[name] = y_prob
            continue

        # Single 5-fold CV pass: compute out-of-fold probabilities + per-fold ROC-AUC & PR-AUC (3x faster!)
        oof_prob = np.zeros(len(y_train), dtype=float)
        fold_rocs, fold_prs = [], []
        for tr_i, va_i in cv.split(X_train, y_train):
            p_fold = clone(pipe)
            p_fold.fit(X_train.iloc[tr_i], y_train[tr_i])
            pr_va = p_fold.predict_proba(X_train.iloc[va_i])[:, 1]
            oof_prob[va_i] = pr_va
            fold_rocs.append(roc_auc_score(y_train[va_i], pr_va))
            fold_prs.append(average_precision_score(y_train[va_i], pr_va))
        cv_roc = np.array(fold_rocs)
        cv_pr = np.array(fold_prs)
        best_thr = find_best_f1_threshold(y_train, oof_prob)

        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred_50 = (y_prob >= 0.50).astype(int)
        y_pred_thr = (y_prob >= best_thr).astype(int)

        roc_val = roc_auc_score(y_test, y_prob)
        pr_val = average_precision_score(y_test, y_prob)

        rec_entry = {
            "model": name,
            "cv_roc_auc_mean": round(float(cv_roc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_roc.std()), 4),
            "cv_pr_auc_mean": round(float(cv_pr.mean()), 4),
            "test_roc_auc": round(float(roc_val), 4),
            "test_roc_auc_ci95": bootstrap_ci(y_test, y_prob, roc_auc_score),
            "test_pr_auc": round(float(pr_val), 4),
            "test_pr_auc_ci95": bootstrap_ci(y_test, y_prob, average_precision_score),
            "test_accuracy_050": round(float((y_pred_50 == y_test).mean()), 4),
            "test_precision_050": round(float(precision_score(y_test, y_pred_50, zero_division=0)), 4),
            "test_recall_050": round(float(recall_score(y_test, y_pred_50, zero_division=0)), 4),
            "test_f1_050": round(float(f1_score(y_test, y_pred_50, zero_division=0)), 4),
            "tuned_threshold": round(float(best_thr), 3),
            "test_precision_tuned": round(float(precision_score(y_test, y_pred_thr, zero_division=0)), 4),
            "test_recall_tuned": round(float(recall_score(y_test, y_pred_thr, zero_division=0)), 4),
            "test_f1_tuned": round(float(f1_score(y_test, y_pred_thr, zero_division=0)), 4),
            "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
            "log_loss": round(float(log_loss(y_test, y_prob)), 4),
            "train_time_s": round(float(train_time), 2),
        }
        results_list.append(rec_entry)
        fitted_pipes[name] = pipe
        test_probs[name] = y_prob
        print(
            f"  {name:22s} | ROC={roc_val:.4f} | PR-AUC={pr_val:.4f} | "
            f"F1@0.5={rec_entry['test_f1_050']:.4f} | F1@{best_thr:.2f}={rec_entry['test_f1_tuned']:.4f} | "
            f"Brier={rec_entry['brier_score']:.4f} | {train_time:.1f}s"
        )

    # Select best model by PR-AUC (tie-break ROC-AUC) excluding Dummy
    candidates = [r for r in results_list if r["model"] != "Dummy (Majority)"]
    best_entry = max(candidates, key=lambda r: (r["cv_roc_auc_mean"], r["cv_pr_auc_mean"]))
    best_name = best_entry["model"]
    best_pipe = fitted_pipes[best_name]
    best_prob = test_probs[best_name]
    best_thr = best_entry["tuned_threshold"]

    # Extract Logistic Regression Odds Ratios (interpretable drivers)
    lr_pipe = fitted_pipes["Logistic Regression"]
    lr_names = lr_pipe.named_steps["prep"].get_feature_names_out()
    lr_coefs = lr_pipe.named_steps["clf"].coef_[0]
    or_df = pd.DataFrame(
        {
            "feature": [n.replace("bin__", "").replace("cat__", "").replace("num__", "") for n in lr_names],
            "coef": lr_coefs,
            "odds_ratio": np.exp(lr_coefs),
        }
    )
    top_pos_or = or_df.sort_values("coef", ascending=False).head(10).to_dict(orient="records")
    top_neg_or = or_df.sort_values("coef", ascending=True).head(8).to_dict(orient="records")
    for lst in (top_pos_or, top_neg_or):
        for r in lst:
            r["coef"] = round(float(r["coef"]), 4)
            r["odds_ratio"] = round(float(r["odds_ratio"]), 3)

    # Permutation Importance on test set for the best model (model-agnostic, fair across original columns!)
    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=1
    )
    perm_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    top_perm = [
        {
            "feature": r["feature"],
            "importance_mean": round(float(r["importance_mean"]), 4),
            "importance_std": round(float(r["importance_std"]), 4),
        }
        for _, r in perm_df.head(15).iterrows()
    ]

    # Slice-based Error Analysis (False Negatives & False Positives across key subpopulations)
    err_df = raw_df.iloc[idx_test].copy()
    err_df["y_true"] = y_test
    err_df["y_prob"] = best_prob
    err_df["y_pred"] = (best_prob >= best_thr).astype(int)
    err_df["fn"] = ((err_df["y_true"] == 1) & (err_df["y_pred"] == 0)).astype(int)
    err_df["fp"] = ((err_df["y_true"] == 0) & (err_df["y_pred"] == 1)).astype(int)
    err_df["health_insurance_label"] = err_df["health_insurance"].map({1.0: "Insured", 0.0: "Uninsured"}).fillna("Unknown")
    recc_col = "doctor_recc_h1n1" if target == "h1n1_vaccine" else "doctor_recc_seasonal"
    err_df["doc_recc_label"] = err_df[recc_col].map({1.0: "Recommended", 0.0: "Not Recommended"}).fillna("Missing")
    err_df["income_poverty_label"] = err_df["income_poverty"].fillna("Unknown")

    error_slices = {}
    for scol in ["age_group", "health_insurance_label", "doc_recc_label", "income_poverty_label", "race"]:
        rows = []
        for grp, sub in err_df.groupby(scol):
            roc_s = roc_auc_score(sub["y_true"], sub["y_prob"]) if sub["y_true"].nunique() > 1 else None
            fn_rate = sub["fn"].sum() / max(sub["y_true"].sum(), 1)
            fp_rate = sub["fp"].sum() / max((sub["y_true"] == 0).sum(), 1)
            rows.append(
                {
                    "group": str(grp),
                    "n": int(len(sub)),
                    "actual_rate_pct": round(float(sub["y_true"].mean() * 100), 2),
                    "roc_auc": round(float(roc_s), 4) if roc_s is not None else None,
                    "fn_rate_pct": round(float(fn_rate * 100), 2),
                    "fp_rate_pct": round(float(fp_rate * 100), 2),
                    "fn_count": int(sub["fn"].sum()),
                    "fp_count": int(sub["fp"].sum()),
                }
            )
        error_slices[scol] = rows

    # Confusion matrix at both 0.50 and tuned threshold
    cm_50 = confusion_matrix(y_test, (best_prob >= 0.50).astype(int)).tolist()
    cm_thr = confusion_matrix(y_test, (best_prob >= best_thr).astype(int)).tolist()

    # Profile of False Negatives vs True Positives (why did the model miss vaccinated respondents?)
    tp_sub = err_df[(err_df["y_true"] == 1) & (err_df["y_pred"] == 1)]
    fn_sub = err_df[(err_df["y_true"] == 1) & (err_df["y_pred"] == 0)]
    fp_sub = err_df[(err_df["y_true"] == 0) & (err_df["y_pred"] == 1)]
    tn_sub = err_df[(err_df["y_true"] == 0) & (err_df["y_pred"] == 0)]
    eff_col = "opinion_h1n1_vacc_effective" if target == "h1n1_vaccine" else "opinion_seas_vacc_effective"
    risk_col = "opinion_h1n1_risk" if target == "h1n1_vaccine" else "opinion_seas_risk"

    error_profile = {
        "TP": {"n": int(len(tp_sub)), "doc_recc_pct": round(float(tp_sub[recc_col].mean() * 100), 1), "avg_eff": round(float(tp_sub[eff_col].mean()), 2), "avg_risk": round(float(tp_sub[risk_col].mean()), 2), "insured_missing_pct": round(float(tp_sub["health_insurance"].isna().mean() * 100), 1)},
        "FN": {"n": int(len(fn_sub)), "doc_recc_pct": round(float(fn_sub[recc_col].mean() * 100), 1), "avg_eff": round(float(fn_sub[eff_col].mean()), 2), "avg_risk": round(float(fn_sub[risk_col].mean()), 2), "insured_missing_pct": round(float(fn_sub["health_insurance"].isna().mean() * 100), 1)},
        "FP": {"n": int(len(fp_sub)), "doc_recc_pct": round(float(fp_sub[recc_col].mean() * 100), 1), "avg_eff": round(float(fp_sub[eff_col].mean()), 2), "avg_risk": round(float(fp_sub[risk_col].mean()), 2), "insured_missing_pct": round(float(fp_sub["health_insurance"].isna().mean() * 100), 1)},
        "TN": {"n": int(len(tn_sub)), "doc_recc_pct": round(float(tn_sub[recc_col].mean() * 100), 1), "avg_eff": round(float(tn_sub[eff_col].mean()), 2), "avg_risk": round(float(tn_sub[risk_col].mean()), 2), "insured_missing_pct": round(float(tn_sub["health_insurance"].isna().mean() * 100), 1)},
    }

    summary = {
        "target": target,
        "train_n": int(len(y_train)),
        "test_n": int(len(y_test)),
        "train_pos_rate_pct": round(float(y_train.mean() * 100), 2),
        "test_pos_rate_pct": round(float(y_test.mean() * 100), 2),
        "opinion_encoding_ablation": ablation,
        "models": results_list,
        "best_model": best_name,
        "best_tuned_threshold": round(float(best_thr), 3),
        "confusion_matrix_050": cm_50,
        "confusion_matrix_tuned": cm_thr,
        "top_permutation_importance": top_perm,
        "lr_top_positive_odds_ratios": top_pos_or,
        "lr_top_negative_odds_ratios": top_neg_or,
        "error_slices": error_slices,
        "error_profile": error_profile,
    }
    artifacts = {
        "y_test": y_test,
        "test_probs": test_probs,
        "best_name": best_name,
        "best_prob": best_prob,
        "best_thr": best_thr,
        "cm_50": cm_50,
        "cm_thr": cm_thr,
        "respondent_ids": raw_df.iloc[idx_test]["respondent_id"].to_numpy(),
    }
    return summary, artifacts


def plot_roc_pr(h_art: dict, s_art: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8))
    model_colors = {
        "Logistic Regression": "#0F4C5C",
        "LR (Balanced)": "#64748B",
        "Random Forest": "#2A9D8F",
        "Gradient Boosting": "#D97706",
        "HistGradientBoosting": "#C2410C",
    }
    for row_i, (label, art) in enumerate([("H1N1 Vaccine (21.2% positive)", h_art), ("Seasonal Vaccine (46.6% positive)", s_art)]):
        ax_roc, ax_pr = axes[row_i, 0], axes[row_i, 1]
        y_t = art["y_test"]
        for mname, col in model_colors.items():
            p = art["test_probs"][mname]
            fpr, tpr, _ = roc_curve(y_t, p)
            auc = roc_auc_score(y_t, p)
            ax_roc.plot(fpr, tpr, color=col, linewidth=2.0 if mname == art["best_name"] else 1.4, linestyle="--" if "Balanced" in mname else "-", label=f"{mname} (AUC={auc:.3f})")

            prec, rec, _ = precision_recall_curve(y_t, p)
            ap = average_precision_score(y_t, p)
            ax_pr.plot(rec, prec, color=col, linewidth=2.0 if mname == art["best_name"] else 1.4, linestyle="--" if "Balanced" in mname else "-", label=f"{mname} (AP={ap:.3f})")

        ax_roc.plot([0, 1], [0, 1], color="#CBD5E1", linestyle=":", linewidth=1.2)
        ax_roc.set_title(f"{label} — ROC Curve", fontsize=11.5, fontweight="bold", loc="left")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

        base_rate = y_t.mean()
        ax_pr.axhline(base_rate, color="#94A3B8", linestyle=":", linewidth=1.2, label=f"No-skill baseline ({base_rate:.2f})")
        ax_pr.set_title(f"{label} — Precision-Recall Curve", fontsize=11.5, fontweight="bold", loc="left")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="white")

    fig.suptitle("Phase 3 Model Comparison: ROC-AUC & PR-AUC on 20% Stratified Holdout Test Set", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_calibration_and_thresholds(h_art: dict, s_art: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    cal_models = [("Logistic Regression", "#0F4C5C"), ("Random Forest", "#2A9D8F"), ("HistGradientBoosting", "#C2410C")]

    for row_i, (label, art) in enumerate([("H1N1 Vaccine", h_art), ("Seasonal Vaccine", s_art)]):
        ax_c, ax_t = axes[row_i, 0], axes[row_i, 1]
        y_t = art["y_test"]
        for mname, col in cal_models:
            prob_true, prob_pred = calibration_curve(y_t, art["test_probs"][mname], n_bins=10, strategy="quantile")
            brier = brier_score_loss(y_t, art["test_probs"][mname])
            ax_c.plot(prob_pred, prob_true, marker="o", linewidth=1.8, color=col, label=f"{mname} (Brier={brier:.3f})")
        ax_c.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.1, label="Perfectly calibrated")
        ax_c.set_title(f"{label} — Calibration (Quantile Bins)", fontsize=11.5, fontweight="bold", loc="left")
        ax_c.set_xlabel("Mean Predicted Probability")
        ax_c.set_ylabel("Observed Vaccination Rate")
        ax_c.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

        # Threshold trade-off curve for best model
        p = art["best_prob"]
        thrs = np.linspace(0.05, 0.90, 86)
        precs = [precision_score(y_t, (p >= t).astype(int), zero_division=0) for t in thrs]
        recs = [recall_score(y_t, (p >= t).astype(int), zero_division=0) for t in thrs]
        f1s = [f1_score(y_t, (p >= t).astype(int), zero_division=0) for t in thrs]
        ax_t.plot(thrs, precs, label="Precision", color="#0F4C5C", linewidth=2.0)
        ax_t.plot(thrs, recs, label="Recall", color="#D97706", linewidth=2.0)
        ax_t.plot(thrs, f1s, label="F1 Score", color="#2A9D8F", linewidth=2.4)
        ax_t.axvline(0.50, color="#94A3B8", linestyle=":", linewidth=1.2, label="Default (0.50)")
        ax_t.axvline(art["best_thr"], color="#C2410C", linestyle="--", linewidth=1.5, label=f"CV-Tuned F1 ({art['best_thr']:.2f})")
        ax_t.set_title(f"{label} ({art['best_name']}) — Threshold Trade-Off", fontsize=11.5, fontweight="bold", loc="left")
        ax_t.set_xlabel("Classification Threshold")
        ax_t.set_ylabel("Score")
        ax_t.set_ylim(0, 1.02)
        ax_t.legend(loc="best", fontsize=8.2, frameon=True, facecolor="white")

    fig.suptitle("Probability Calibration & Operating Threshold Tuning (Out-of-Fold Optimized)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_importance_and_odds(h_sum: dict, s_sum: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))

    # Top row: Permutation importance for both targets
    for col_i, (title, sm, color) in enumerate([
        (f"H1N1 — Top 12 Permutation Predictors ({h_sum['best_model']})", h_sum, C_H1N1),
        (f"Seasonal — Top 12 Permutation Predictors ({s_sum['best_model']})", s_sum, C_SEAS),
    ]):
        ax = axes[0, col_i]
        items = sm["top_permutation_importance"][:12][::-1]
        names = [i["feature"] for i in items]
        vals = [i["importance_mean"] for i in items]
        errs = [i["importance_std"] for i in items]
        ax.barh(names, vals, xerr=errs, color=color, height=0.68, ecolor="#334155", capsize=2.5)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel("Mean Drop in Test ROC-AUC When Permuted")

    # Bottom row: Logistic Regression Odds Ratios (Top positive + negative drivers)
    for col_i, (title, sm, pos_c, neg_c) in enumerate([
        ("H1N1 — Logistic Regression Odds Ratios (Drivers)", h_sum, C_H1N1, C_ALERT),
        ("Seasonal — Logistic Regression Odds Ratios (Drivers)", s_sum, C_SEAS, C_ALERT),
    ]):
        ax = axes[1, col_i]
        combined = sm["lr_top_negative_odds_ratios"][:5] + sm["lr_top_positive_odds_ratios"][:7][::-1]
        names = [r["feature"][:38] for r in combined]
        coefs = [r["coef"] for r in combined]
        ors = [r["odds_ratio"] for r in combined]
        cols = [pos_c if c >= 0 else neg_c for c in coefs]
        bars = ax.barh(names, coefs, color=cols, height=0.66)
        ax.axvline(0, color="#0F172A", linewidth=1.0)
        for b, c, o in zip(bars, coefs, ors):
            offset = 0.05 if c >= 0 else -0.05
            ax.text(c + offset, b.get_y() + b.get_height() / 2, f"OR={o:.2f}", va="center", ha="left" if c >= 0 else "right", fontsize=7.6)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel("Log-Odds Coefficient (annotated with Odds Ratio)")
        ax.set_xlim(min(coefs) - 0.65, max(coefs) + 0.65)

    fig.suptitle("Model Interpretability: Permutation Importance & Interpretable Odds Ratios", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_and_errors(h_sum: dict, h_art: dict, s_sum: dict, s_art: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), gridspec_kw={"width_ratios": [0.9, 1.3]})

    for row_i, (label, sm, art, cmap) in enumerate([
        (f"H1N1 ({art_name})" if False else f"H1N1 — {h_sum['best_model']} (thr={h_art['best_thr']:.2f})", h_sum, h_art, "PuBuGn"),
        (f"Seasonal — {s_sum['best_model']} (thr={s_art['best_thr']:.2f})", s_sum, s_art, "YlOrBr"),
    ]):
        ax_cm, ax_err = axes[row_i, 0], axes[row_i, 1]
        cm = np.array(art["cm_thr"])
        cm_pct = cm / cm.sum() * 100
        labels_cm = np.array([
            [f"TN\n{cm[0,0]:,}\n({cm_pct[0,0]:.1f}%)", f"FP\n{cm[0,1]:,}\n({cm_pct[0,1]:.1f}%)"],
            [f"FN\n{cm[1,0]:,}\n({cm_pct[1,0]:.1f}%)", f"TP\n{cm[1,1]:,}\n({cm_pct[1,1]:.1f}%)"],
        ])
        sns.heatmap(cm_pct, annot=labels_cm, fmt="", cmap=cmap, cbar=False, linewidths=2, linecolor="white", ax=ax_cm, annot_kws={"fontsize": 10.5, "fontweight": "bold"})
        ax_cm.set_xticklabels(["Predicted 0", "Predicted 1"])
        ax_cm.set_yticklabels(["Actual 0", "Actual 1"], rotation=90, va="center")
        ax_cm.set_title(f"{label}\nConfusion Matrix (Test n={len(art['y_test']):,})", fontsize=10.8, fontweight="bold")

        # Slice-based ROC-AUC & FN rate across age_group + insurance
        slices = sm["error_slices"]["health_insurance_label"] + sm["error_slices"]["doc_recc_label"]
        grps = [f"{r['group']} (n={r['n']})" for r in slices]
        fn_r = [r["fn_rate_pct"] for r in slices]
        fp_r = [r["fp_rate_pct"] for r in slices]
        y = np.arange(len(grps))[::-1]
        ax_err.barh(y + 0.18, fn_r, height=0.34, color=C_ALERT, label="False Negative Rate (%)")
        ax_err.barh(y - 0.18, fp_r, height=0.34, color="#475569", label="False Positive Rate (%)")
        for yi, vf, vp in zip(y, fn_r, fp_r):
            ax_err.text(vf + 0.8, yi + 0.18, f"{vf:.1f}%", va="center", fontsize=7.8)
            ax_err.text(vp + 0.8, yi - 0.18, f"{vp:.1f}%", va="center", fontsize=7.8)
        ax_err.set_yticks(y)
        ax_err.set_yticklabels(grps, fontsize=8.5)
        ax_err.set_xlim(0, 95)
        ax_err.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax_err.set_title("Slice Error Analysis: Insurance & Doctor Recommendation", fontsize=10.8, fontweight="bold", loc="left")
        ax_err.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.2, frameon=True, facecolor="white")

    fig.suptitle("Confusion Matrices & Subpopulation Error Analysis (Where Survey Signals Fall Short)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    PRED_CSV.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(RAW_CSV)

    h1n1_sum, h1n1_art = run_target_pipeline(raw_df, "h1n1_vaccine")
    seas_sum, seas_art = run_target_pipeline(raw_df, "seasonal_vaccine")

    # Save figures
    plot_roc_pr(h1n1_art, seas_art, FIG_DIR / "ml_01_roc_and_pr_curves.png")
    plot_calibration_and_thresholds(h1n1_art, seas_art, FIG_DIR / "ml_02_calibration_and_thresholds.png")
    plot_importance_and_odds(h1n1_sum, seas_sum, FIG_DIR / "ml_03_feature_importance_and_odds_ratios.png")
    plot_confusion_and_errors(h1n1_sum, h1n1_art, seas_sum, seas_art, FIG_DIR / "ml_04_confusion_matrices_and_error_analysis.png")

    # Export test predictions CSV (separate splits joined cleanly on respondent_id)
    h_pred = pd.DataFrame(
        {
            "respondent_id": h1n1_art["respondent_ids"],
            "h1n1_actual": h1n1_art["y_test"],
            "h1n1_pred_prob": np.round(h1n1_art["best_prob"], 4),
            "h1n1_pred_label_tuned": (h1n1_art["best_prob"] >= h1n1_art["best_thr"]).astype(int),
        }
    )
    s_pred = pd.DataFrame(
        {
            "respondent_id": seas_art["respondent_ids"],
            "seasonal_actual": seas_art["y_test"],
            "seasonal_pred_prob": np.round(seas_art["best_prob"], 4),
            "seasonal_pred_label_tuned": (seas_art["best_prob"] >= seas_art["best_thr"]).astype(int),
        }
    )
    pred_out = h_pred.merge(s_pred, on="respondent_id", how="outer").sort_values("respondent_id")
    pred_out.to_csv(PRED_CSV, index=False)

    payload = {
        "h1n1_vaccine": h1n1_sum,
        "seasonal_vaccine": seas_sum,
        "notes": {
            "split_strategy": "80/20 stratified train_test_split per target (random_state=42) BEFORE fitting preprocessing.",
            "leakage_guard": "Both respondent_id and the alternate vaccine target are strictly excluded from every feature set.",
            "threshold_selection": "Optimal F1 threshold selected strictly from 5-fold out-of-fold probabilities on training set.",
            "opinion_coding": "Ratings 1-5 include 3 = 'Don't know', so one-hot encoding is ablated against numeric ordinal encoding in CV.",
        },
    }
    METRICS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== PHASE 3 MODELING COMPLETE ===")
    print(f"Best H1N1 model: {h1n1_sum['best_model']} | Test ROC-AUC={next(r['test_roc_auc'] for r in h1n1_sum['models'] if r['model']==h1n1_sum['best_model'])} | Test PR-AUC={next(r['test_pr_auc'] for r in h1n1_sum['models'] if r['model']==h1n1_sum['best_model'])}")
    print(f"Best Seasonal model: {seas_sum['best_model']} | Test ROC-AUC={next(r['test_roc_auc'] for r in seas_sum['models'] if r['model']==seas_sum['best_model'])} | Test PR-AUC={next(r['test_pr_auc'] for r in seas_sum['models'] if r['model']==seas_sum['best_model'])}")
    print(f"Saved metrics to {METRICS_JSON}, predictions to {PRED_CSV}, and 4 plots to {FIG_DIR}")


if __name__ == "__main__":
    main()
