import json
import os
import sqlite3
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from db_service import (
    DB_PATH,
    STATE_COORDS,
    load_court_metrics,
    normalize_state,
)

warnings.filterwarnings("ignore")

CLASS_NAMES = ["Low", "Medium", "High"]
os.makedirs("models", exist_ok=True)


def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM projects", conn)
    pmgsy_df = pd.read_sql("SELECT * FROM pmgsy_district_progress", conn)
    scm_df = pd.read_sql("SELECT * FROM scm_projects", conn)
    conn.close()

    _, state_court_map, default_pendency = load_court_metrics()

    df["state_norm"] = df["state"].apply(normalize_state)
    df["state_pending_cases"] = df["state_norm"].map(
        lambda s: state_court_map.get(s, {}).get("state_pending_cases", default_pendency)
    )
    df["hc_clearance_rate"] = df["state_norm"].map(
        lambda s: state_court_map.get(s, {}).get("hc_clearance_rate", 95.0)
    )
    df["lc_clearance_rate"] = df["state_norm"].map(
        lambda s: state_court_map.get(s, {}).get("lc_clearance_rate", 89.0)
    )
    df["courthall_shortfall_pct"] = df["state_norm"].map(
        lambda s: state_court_map.get(s, {}).get("courthall_shortfall_pct", 14.7)
    )

    return df, pmgsy_df, scm_df, state_court_map, default_pendency


def main():
    df, pmgsy_df, scm_df, state_court_map, default_pendency = load_data()

    # 3-class classification target: Low (<=0 mo), Medium (1-24 mo), High (>24 mo)
    df["delay_risk"] = df["delay_months"].apply(lambda m: 0 if m <= 0 else (1 if m <= 24 else 2))

    # Administrative timeline features
    df["approval_dt"] = pd.to_datetime(df["approval_date"], errors="coerce")
    df["orig_comm_dt"] = pd.to_datetime(df["orig_commissioning_date"], errors="coerce")
    ref_date = pd.Timestamp("2025-02-01")
    df["project_age_months"] = ((ref_date - df["approval_dt"]).dt.days / 30.44).clip(lower=0)
    df["planned_duration_months"] = ((df["orig_comm_dt"] - df["approval_dt"]).dt.days / 30.44).clip(lower=1)

    cat_features = [c for c in ["state", "sector", "agency"] if c in df.columns]
    num_features = [
        c
        for c in [
            "physical_progress_pct",
            "project_age_months",
            "planned_duration_months",
            "orig_cost_cr",
            "cost_overrun_pct",
            "expenditure_ratio",
            "state_pending_cases",
        ]
        if c in df.columns
    ]

    X = df[cat_features + num_features].copy()
    y = df["delay_risk"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    def make_preprocessor():
        return ColumnTransformer([
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_features,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_features,
            ),
        ])

    classifiers = {
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=12, class_weight="balanced", random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
        ),
    }

    best_name, best_pipe, best_f1 = None, None, -1.0
    model_comparison = []

    for name, clf in classifiers.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        report = classification_report(y_test, preds, target_names=CLASS_NAMES, output_dict=True)
        macro_f1 = round(float(f1_score(y_test, preds, average="macro")), 4)

        model_comparison.append({
            "model": name,
            "accuracy": round(float(report["accuracy"]), 4),
            "macro_f1": macro_f1,
            "f1_low": round(float(report["Low"]["f1-score"]), 4),
            "f1_medium": round(float(report["Medium"]["f1-score"]), 4),
            "f1_high": round(float(report["High"]["f1-score"]), 4),
        })

        if macro_f1 > best_f1:
            best_f1, best_name, best_pipe = macro_f1, name, pipe

    joblib.dump(best_pipe, "models/model_pipeline.joblib")

    # Feature-importance analysis from best classifier
    prep_fitted = best_pipe.named_steps["prep"]
    clf_fitted = best_pipe.named_steps["clf"]
    cat_names = prep_fitted.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_features)
    all_names = np.concatenate([num_features, cat_names])
    importances = (
        clf_fitted.feature_importances_
        if hasattr(clf_fitted, "feature_importances_")
        else np.mean(np.abs(clf_fitted.coef_), axis=0)
    )
    feat_imp = (
        pd.DataFrame({"feature": all_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(14)
        .to_dict(orient="records")
    )

    # Prediction report for sample cases (real test cases across Low / Medium / High)
    test_preds = best_pipe.predict(X_test)
    test_probs = best_pipe.predict_proba(X_test)

    sample_df = X_test.copy()
    sample_df["project_code"] = df.loc[X_test.index, "project_code"].values
    sample_df["project_name"] = df.loc[X_test.index, "project_name"].values
    sample_df["actual_risk"] = [CLASS_NAMES[i] for i in y_test]
    sample_df["predicted_risk"] = [CLASS_NAMES[i] for i in test_preds]
    sample_df["prob_low"] = np.round(test_probs[:, 0] * 100, 1)
    sample_df["prob_medium"] = np.round(test_probs[:, 1] * 100, 1)
    sample_df["prob_high"] = np.round(test_probs[:, 2] * 100, 1)
    sample_cases = (
        sample_df.groupby("actual_risk", group_keys=False)
        .head(6)
        .fillna(0)
        .to_dict(orient="records")
    )

    # State summary for GIS & Analytics
    pmgsy_df["state_norm"] = pmgsy_df["state_name"].apply(normalize_state)
    pmgsy_by_state = (
        pmgsy_df.groupby("state_norm")
        .agg(
            pmgsy_districts=("district_name", "nunique"),
            pmgsy_avg_completion=("work_completion_rate_pct", "mean"),
        )
        .to_dict(orient="index")
    )

    scm_df["state_norm"] = scm_df["state_name"].apply(normalize_state)
    scm_by_state = (
        scm_df.groupby("state_norm")
        .agg(
            scm_total=("project_id", "count"),
            scm_la_issues=("has_land_acquisition_mention", "sum"),
            scm_clearance_issues=("has_clearance_mention", "sum"),
        )
        .to_dict(orient="index")
    )

    state_summary = []
    for st, grp in df.groupby("state_norm"):
        lat, lng = STATE_COORDS.get(st, (22.5937, 78.9629))
        court = state_court_map.get(st, {})
        pm = pmgsy_by_state.get(st, {})
        sc = scm_by_state.get(st, {})
        high_c = int((grp["delay_risk"] == 2).sum())
        med_c = int((grp["delay_risk"] == 1).sum())
        low_c = int((grp["delay_risk"] == 0).sum())
        state_summary.append({
            "state": grp["state"].iloc[0],
            "state_norm": st,
            "lat": lat,
            "lng": lng,
            "total_projects": int(len(grp)),
            "high_risk": high_c,
            "medium_risk": med_c,
            "low_risk": low_c,
            "avg_delay_months": round(float(grp["delay_months"].mean()), 1),
            "avg_cost_overrun_pct": round(float(grp["cost_overrun_pct"].mean()), 1),
            "total_orig_cost_cr": round(float(grp["orig_cost_cr"].sum()), 1),
            "state_pending_cases": round(float(grp["state_pending_cases"].median()), 0),
            "hc_clearance_rate": round(float(court.get("hc_clearance_rate", 95.0)), 1),
            "lc_clearance_rate": round(float(court.get("lc_clearance_rate", 89.0)), 1),
            "courthall_shortfall_pct": round(float(court.get("courthall_shortfall_pct", 14.7)), 1),
            "judiciary_budget_per_capita": round(float(court.get("judiciary_budget_per_capita", 146.0)), 0),
            "pmgsy_districts": int(pm.get("pmgsy_districts", 0)),
            "pmgsy_avg_completion": round(float(pm.get("pmgsy_avg_completion", 0.0)), 1),
            "scm_total": int(sc.get("scm_total", 0)),
            "scm_la_issues": int(sc.get("scm_la_issues", 0)),
        })

    sector_summary = [
        {
            "sector": sec,
            "total": int(len(grp)),
            "high_risk": int((grp["delay_risk"] == 2).sum()),
            "medium_risk": int((grp["delay_risk"] == 1).sum()),
            "low_risk": int((grp["delay_risk"] == 0).sum()),
            "avg_delay_months": round(float(grp["delay_months"].mean()), 1),
            "avg_cost_overrun_pct": round(float(grp["cost_overrun_pct"].mean()), 1),
        }
        for sec, grp in df.groupby("sector")
    ]
    sector_summary.sort(key=lambda x: x["total"], reverse=True)

    state_pendency_map = df.groupby("state")["state_pending_cases"].median().round(0).to_dict()
    class_counts = y.value_counts().to_dict()

    metrics_payload = {
        "total_projects": int(len(df)),
        "high_risk_count": int(class_counts.get(2, 0)),
        "medium_risk_count": int(class_counts.get(1, 0)),
        "low_risk_count": int(class_counts.get(0, 0)),
        "avg_delay_months": round(float(df["delay_months"].mean()), 1),
        "total_orig_cost_cr": round(float(df["orig_cost_cr"].sum()), 1),
        "pmgsy_total_rows": int(len(pmgsy_df)),
        "scm_total_rows": int(len(scm_df)),
        "scm_la_flagged": int(scm_df["has_land_acquisition_mention"].fillna(0).sum()),
        "scm_clearance_flagged": int(scm_df["has_clearance_mention"].fillna(0).sum()),
        "best_model": best_name,
        "best_macro_f1": best_f1,
        "model_comparison": model_comparison,
        "feature_importance": feat_imp,
        "sample_cases": sample_cases,
        "state_summary": state_summary,
        "sector_summary": sector_summary,
        "dropdowns": {
            "states": sorted(df["state"].dropna().unique().tolist()),
            "sectors": sorted(df["sector"].dropna().unique().tolist()),
            "agencies": sorted(df["agency"].dropna().unique().tolist()),
            "state_pendency_map": state_pendency_map,
            "state_judicial_map": state_court_map,
            "default_pendency": round(default_pendency, 0),
        },
    }

    with open("models/dashboard_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"[SUCCESS] Best Multiclass Classifier: {best_name} (Macro F1: {best_f1})")
    print("[SUCCESS] Saved models/model_pipeline.joblib and models/dashboard_metrics.json")


if __name__ == "__main__":
    main()
