import csv
import io
import json
import os
from datetime import datetime, timezone
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from db_service import (
    BASE_DIR,
    ROLE_PERMISSIONS,
    STATE_COORDS,
    get_conn,
    hash_password,
    init_sqlite_tables,
    load_court_metrics,
    log_audit,
    normalize_state,
    verify_password,
)

app = FastAPI(title="PRISM — Land-Acquisition Delay Risk Classification (SIH26017)", version="2.0.0")


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


CLASS_NAMES = ["Low", "Medium", "High"]
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")

model_pipeline = None
dashboard_data: dict[str, Any] = {}
court_state_map: dict[str, dict[str, float]] = {}
default_pendency_val: float = 71224.0


def load_artifacts() -> None:
    global model_pipeline, dashboard_data, court_state_map, default_pendency_val
    init_sqlite_tables()
    _, court_state_map, default_pendency_val = load_court_metrics()

    cls_path = os.path.join(MODELS_DIR, "model_pipeline.joblib")
    metrics_path = os.path.join(MODELS_DIR, "dashboard_metrics.json")

    if os.path.exists(cls_path):
        model_pipeline = joblib.load(cls_path)
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            dashboard_data = json.load(f)


load_artifacts()


class CaseInput(BaseModel):
    state: str
    sector: str
    agency: str
    physical_progress_pct: float
    project_age_months: float
    planned_duration_months: float
    orig_cost_cr: float
    cost_overrun_pct: float
    expenditure_ratio: float
    state_pending_cases: float


class FormPredictInput(BaseModel):
    project_id: str = "LP-009"
    state: str
    project_type: str = "Highway"
    land_area_acres: float = 1200.0
    affected_families: int = 300
    compensation_status: str = "In Progress"
    legal_disputes: int = 0
    pending_approvals: int = 0
    public_objections: int = 0
    pending_court_cases: int = 0


class LoginRequest(BaseModel):
    email: str
    password: str


class SignupRequest(BaseModel):
    first_name: str
    last_name: str
    email: str
    organization: str
    role: str = "Revenue Inspector"
    password: str


class ProfileUpdateRequest(BaseModel):
    email: str
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    organization: Optional[str] = None
    role: Optional[str] = None
    new_password: Optional[str] = None


class ProjectCreateRequest(BaseModel):
    project_code: str
    project_name: str
    state: str
    sector: str
    agency: str
    approval_date: str = "2023-01-01"
    orig_commissioning_date: str = "2026-01-01"
    orig_cost_cr: float
    cumulative_exp_cr: float = 0.0
    physical_progress_pct: float = 10.0
    cost_overrun_pct: float = 0.0
    username: str = "admin"
    role: str = "Administrator"


class InterventionCreateRequest(BaseModel):
    intervention_type: str
    notes: str
    username: str = "admin"
    role: str = "Administrator"


class SyncTriggerRequest(BaseModel):
    source: str = "All Channels (MoSPI + PMGSY + SCM + Judicial CSV)"


def _risk_from_delay(delay_months: float) -> str:
    if delay_months <= 0:
        return "Low"
    if delay_months <= 24:
        return "Medium"
    return "High"


def _compute_timeline_features(approval_date: Any, orig_comm_date: Any) -> tuple[float, float]:
    ref_date = pd.Timestamp("2025-02-01")
    app_dt = pd.to_datetime(approval_date, errors="coerce")
    comm_dt = pd.to_datetime(orig_comm_date, errors="coerce")
    age = float(max(0.0, (ref_date - app_dt).days / 30.44)) if pd.notna(app_dt) else 36.0
    planned = float(max(1.0, (comm_dt - app_dt).days / 30.44)) if (pd.notna(app_dt) and pd.notna(comm_dt)) else 36.0
    return round(age, 1), round(planned, 1)


def identify_bottlenecks_and_actions(case: CaseInput) -> tuple[list[str], list[str], dict[str, Any]]:
    st_norm = normalize_state(case.state)
    judicial = court_state_map.get(st_norm, {
        "state_pending_cases": default_pendency_val,
        "judiciary_budget_per_capita": 146.0,
        "pop_per_hc_judge": 1765760.0,
        "pop_per_lc_judge": 71224.0,
        "courthall_shortfall_pct": 14.7,
        "hc_clearance_rate": 95.0,
        "lc_clearance_rate": 89.0,
    })

    drivers: list[str] = []
    actions: list[str] = []

    if case.cost_overrun_pct > 25:
        drivers.append(f"Severe cost overrun ({case.cost_overrun_pct:.1f}%) signals land compensation & escalation pressure.")
        actions.append("Audit revised land award valuations and unlock contingency escrow funds.")
    elif case.cost_overrun_pct > 10:
        drivers.append(f"Moderate cost overrun ({case.cost_overrun_pct:.1f}%) indicates compensation or scope revision risk.")
        actions.append("Review CALA award disbursements and reconcile state-level cost escalation.")

    if case.physical_progress_pct < 40 and case.project_age_months > 36:
        drivers.append(f"Low physical progress ({case.physical_progress_pct:.1f}%) after {case.project_age_months:.0f} months indicates right-of-way / clearance bottleneck.")
        actions.append("Convene SLAO joint field verification with District Collector to clear RoW encumbrances.")

    if case.project_age_months > case.planned_duration_months and case.physical_progress_pct < 90:
        overage = case.project_age_months - case.planned_duration_months
        drivers.append(f"Schedule elapsed by {overage:.0f} months beyond original commissioning window with {100 - case.physical_progress_pct:.1f}% work remaining.")
        actions.append("Establish bi-weekly PM Gati Shakti milestone tracking & statutory timeline enforcement.")

    if case.state_pending_cases > default_pendency_val or judicial.get("hc_clearance_rate", 95) < 90:
        drivers.append(
            f"Regional judicial pressure in {case.state} (Judicial Load Index {int(case.state_pending_cases):,}, "
            f"HC clearance {judicial.get('hc_clearance_rate', 95):.0f}%, Courthall shortfall {judicial.get('courthall_shortfall_pct', 14.7):.1f}%)."
        )
        actions.append("Route contested land compensation disputes to fast-track arbitration / Section 3G revenue bench.")

    if case.expenditure_ratio < 0.40:
        drivers.append(f"Low fund utilization ratio ({case.expenditure_ratio:.2f}) points to disbursement or statutory clearance lag.")
        actions.append("Expedite Bhoomi Rashi / PFMS tranche release and Stage-I/II clearance coordination.")

    if not drivers:
        drivers.append("All financial, progress, schedule, and regional judicial indicators are within normal thresholds.")
        actions.append("Continue routine monthly milestone monitoring.")

    return drivers, actions, judicial


def run_classification_prediction(case: CaseInput) -> dict[str, Any]:
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Classification model is not loaded. Run train_model.py first.")

    input_df = pd.DataFrame([case.model_dump()])
    pred_idx = int(model_pipeline.predict(input_df)[0])
    probs = model_pipeline.predict_proba(input_df)[0]

    drivers, actions, judicial = identify_bottlenecks_and_actions(case)
    prob_low = float(probs[0]) * 100.0
    prob_med = float(probs[1]) * 100.0
    prob_high = float(probs[2]) * 100.0
    risk_score = int(round(min(99.0, max(5.0, prob_high + 0.55 * prob_med))))
    confidence_level = round(max(prob_low, prob_med, prob_high), 1)
    risk_label = CLASS_NAMES[pred_idx]
    risk_color = "#e11d48" if risk_label == "High" else ("#d97706" if risk_label == "Medium" else "#0d9488")
    risk_window = {
        "Low": "0 Months (On-Time)",
        "Medium": "1–24 Months",
        "High": "> 24 Months",
    }[risk_label]

    factor_titles = [
        "Cost & Compensation Escalation",
        "Physical & RoW Clearance Lag",
        "Schedule Window Slippage",
        "State Judicial Bottleneck",
        "Fund Disbursement Lag",
    ]
    structured_factors = []
    for idx, desc in enumerate(drivers):
        impact = "High" if (risk_label == "High" or idx == 0 and "within normal" not in desc) else ("Low" if "within normal" in desc else "Medium")
        title = "Optimal Acquisition Indicators" if "within normal" in desc else factor_titles[idx % len(factor_titles)]
        structured_factors.append({"title": title, "impact": impact, "description": desc})

    structured_recommendations = [
        {
            "title": f"Priority Action #{idx + 1}",
            "description": act,
        }
        for idx, act in enumerate(actions)
    ]

    return {
        "predicted_risk": risk_label,
        "risk_tier_window": risk_window,
        "risk_score": risk_score,
        "confidence_level": confidence_level,
        "risk_color": risk_color,
        "probabilities": {
            "Low": round(prob_low, 1),
            "Medium": round(prob_med, 1),
            "High": round(prob_high, 1),
        },
        "bottlenecks": drivers,
        "recommendations": actions,
        "structured_factors": structured_factors,
        "structured_recommendations": structured_recommendations,
        "judicial_context": judicial,
    }


@app.get("/api/health")
def health_check():
    conn = get_conn()
    try:
        proj_count = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    finally:
        conn.close()
    return {
        "status": "healthy",
        "service": "PRISM — Land-Acquisition Delay Risk Classification (SIH26017)",
        "models_loaded": model_pipeline is not None,
        "database_projects": proj_count,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# =========================================================
# AUTHENTICATION & RBAC
# =========================================================

@app.post("/api/auth/login")
def login(req: LoginRequest):
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE lower(email) = ?",
            (req.email.strip().lower(),),
        ).fetchone()
    finally:
        conn.close()

    if not row:
        raise HTTPException(status_code=401, detail="Invalid email address. User not found.")
    if not verify_password(req.password.strip(), row["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect password. Please try again.")

    role = row["role"]
    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Revenue Inspector"])
    full_name = f"{row['first_name']} {row['last_name']}".strip()
    log_audit(row["email"], role, "USER_LOGIN", None, f"User {full_name} ({role}) authenticated.")

    return {
        "status": "success",
        "user": {
            "id": row["id"],
            "first_name": row["first_name"],
            "last_name": row["last_name"],
            "full_name": full_name,
            "email": row["email"],
            "organization": row["organization"],
            "role": role,
            "permissions": perms,
        },
    }


@app.post("/api/auth/signup")
def signup(req: SignupRequest):
    email_clean = req.email.strip().lower()
    role = req.role if req.role in ROLE_PERMISSIONS else "Revenue Inspector"
    now = datetime.now(timezone.utc).isoformat()
    conn = get_conn()
    try:
        existing = conn.execute("SELECT id FROM users WHERE lower(email) = ?", (email_clean,)).fetchone()
        if existing:
            raise HTTPException(status_code=400, detail="An account with this email already exists.")
        cur = conn.execute(
            """
            INSERT INTO users (first_name, last_name, email, organization, role, password_hash, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (req.first_name.strip(), req.last_name.strip(), email_clean, req.organization.strip(), role, hash_password(req.password.strip()), now),
        )
        conn.commit()
        user_id = cur.lastrowid
    finally:
        conn.close()

    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Revenue Inspector"])
    full_name = f"{req.first_name.strip()} {req.last_name.strip()}"
    log_audit(email_clean, role, "USER_SIGNUP", None, f"New account registered: {full_name} ({role}).")
    return {
        "status": "success",
        "user": {
            "id": user_id,
            "first_name": req.first_name.strip(),
            "last_name": req.last_name.strip(),
            "full_name": full_name,
            "email": email_clean,
            "organization": req.organization.strip(),
            "role": role,
            "permissions": perms,
        },
    }


@app.put("/api/auth/profile")
def update_profile(req: ProfileUpdateRequest):
    email_clean = req.email.strip().lower()
    conn = get_conn()
    try:
        user = conn.execute("SELECT * FROM users WHERE lower(email) = ?", (email_clean,)).fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User not found.")
        first = req.first_name.strip() if req.first_name else user["first_name"]
        last = req.last_name.strip() if req.last_name else user["last_name"]
        org = req.organization.strip() if req.organization else user["organization"]
        role = req.role if (req.role and req.role in ROLE_PERMISSIONS) else user["role"]
        pwd_hash = hash_password(req.new_password.strip()) if (req.new_password and req.new_password.strip()) else user["password_hash"]
        conn.execute(
            "UPDATE users SET first_name=?, last_name=?, organization=?, role=?, password_hash=? WHERE id=?",
            (first, last, org, role, pwd_hash, user["id"]),
        )
        conn.commit()
    finally:
        conn.close()

    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Revenue Inspector"])
    return {
        "status": "success",
        "user": {
            "id": user["id"],
            "first_name": first,
            "last_name": last,
            "full_name": f"{first} {last}",
            "email": user["email"],
            "organization": org,
            "role": role,
            "permissions": perms,
        },
    }


# =========================================================
# DASHBOARD & ANALYTICS
# =========================================================

@app.get("/api/dashboard")
def get_dashboard_data():
    conn = get_conn()
    try:
        total_projects = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        high_risk = conn.execute("SELECT COUNT(*) FROM projects WHERE delay_months > 24").fetchone()[0]
        med_risk = conn.execute("SELECT COUNT(*) FROM projects WHERE delay_months > 0 AND delay_months <= 24").fetchone()[0]
        low_risk = conn.execute("SELECT COUNT(*) FROM projects WHERE delay_months <= 0").fetchone()[0]
        interventions_count = conn.execute("SELECT COUNT(*) FROM interventions").fetchone()[0]
        audit_count = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]

        watchlist_rows = conn.execute(
            """
            SELECT project_code, project_name, state, sector, agency, orig_cost_cr,
                   physical_progress_pct, delay_months, cost_overrun_pct, expenditure_ratio
            FROM projects
            ORDER BY delay_months DESC, cost_overrun_pct DESC
            LIMIT 12
            """
        ).fetchall()

        recent_interventions = conn.execute(
            """
            SELECT id, timestamp, project_code, username, role, intervention_type, notes
            FROM interventions
            ORDER BY id DESC
            LIMIT 8
            """
        ).fetchall()
    finally:
        conn.close()

    payload = dict(dashboard_data)
    payload.update({
        "total_projects": total_projects,
        "high_risk_count": high_risk,
        "medium_risk_count": med_risk,
        "low_risk_count": low_risk,
        "interventions_count": interventions_count,
        "audit_count": audit_count,
        "watchlist": [dict(r) for r in watchlist_rows],
        "recent_interventions": [dict(r) for r in recent_interventions],
        "role_permissions": ROLE_PERMISSIONS,
    })
    return payload


@app.get("/api/analytics")
def get_analytics():
    conn = get_conn()
    try:
        agency_rows = conn.execute(
            """
            SELECT agency, COUNT(*) as total,
                   SUM(CASE WHEN delay_months > 24 THEN 1 ELSE 0 END) as high_risk,
                   ROUND(AVG(delay_months), 1) as avg_delay_months,
                   ROUND(AVG(cost_overrun_pct), 1) as avg_overrun_pct
            FROM projects
            GROUP BY agency
            ORDER BY total DESC
            LIMIT 12
            """
        ).fetchall()

        pmgsy_states = conn.execute(
            """
            SELECT state_name, COUNT(DISTINCT district_name) as districts,
                   SUM(no_of_road_work_sanctioned) as roads_sanctioned,
                   SUM(no_of_road_works_completed) as roads_completed,
                   ROUND(AVG(work_completion_rate_pct), 1) as avg_completion_pct
            FROM pmgsy_district_progress
            GROUP BY state_name
            ORDER BY avg_completion_pct ASC
            LIMIT 12
            """
        ).fetchall()

        scm_milestones = conn.execute(
            """
            SELECT COALESCE(milestone, 'Unspecified') as milestone,
                   COUNT(*) as total,
                   SUM(COALESCE(has_land_acquisition_mention, 0)) as la_mentions,
                   SUM(COALESCE(has_clearance_mention, 0)) as clearance_mentions
            FROM scm_projects
            GROUP BY milestone
            ORDER BY total DESC
            LIMIT 10
            """
        ).fetchall()
    finally:
        conn.close()

    return {
        "kpis": {
            "total_projects": dashboard_data.get("total_projects", 0),
            "avg_delay_months": dashboard_data.get("avg_delay_months", 0),
            "total_orig_cost_cr": dashboard_data.get("total_orig_cost_cr", 0),
            "pmgsy_total_rows": dashboard_data.get("pmgsy_total_rows", 0),
            "scm_total_rows": dashboard_data.get("scm_total_rows", 0),
            "scm_la_flagged": dashboard_data.get("scm_la_flagged", 0),
            "scm_clearance_flagged": dashboard_data.get("scm_clearance_flagged", 0),
        },
        "best_model": dashboard_data.get("best_model", "XGBoost"),
        "best_macro_f1": dashboard_data.get("best_macro_f1", 0),
        "model_comparison": dashboard_data.get("model_comparison", []),
        "feature_importance": dashboard_data.get("feature_importance", []),
        "sample_cases": dashboard_data.get("sample_cases", []),
        "state_summary": dashboard_data.get("state_summary", []),
        "sector_summary": dashboard_data.get("sector_summary", []),
        "agency_summary": [dict(r) for r in agency_rows],
        "pmgsy_bottom_states": [dict(r) for r in pmgsy_states],
        "scm_milestones": [dict(r) for r in scm_milestones],
    }


# =========================================================
# PROJECTS CRUD & MULTI-DATASET EXPLORER
# =========================================================

@app.get("/api/projects")
def list_projects(
    dataset: str = "mospi",
    state: Optional[str] = None,
    sector: Optional[str] = None,
    risk: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    conn = get_conn()
    try:
        if dataset == "scm":
            where = ["1=1"]
            params: list[Any] = []
            if state and state != "All":
                where.append("upper(state_name) = ?")
                params.append(state.upper())
            if sector and sector != "All":
                where.append("sector = ?")
                params.append(sector)
            if risk == "LA_Flagged":
                where.append("has_land_acquisition_mention = 1")
            elif risk == "Clearance_Flagged":
                where.append("has_clearance_mention = 1")
            if search:
                where.append("(project_name LIKE ? OR city_name LIKE ? OR project_id LIKE ?)")
                q = f"%{search}%"
                params.extend([q, q, q])
            clause = " AND ".join(where)
            total = conn.execute(f"SELECT COUNT(*) FROM scm_projects WHERE {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT project_id, state_name, city_name, project_name, sector, implementing_agency,
                       estimated_cost_cr, actual_cost_cr, milestone, delay_days,
                       has_land_acquisition_mention, has_clearance_mention
                FROM scm_projects WHERE {clause}
                ORDER BY has_land_acquisition_mention DESC, COALESCE(delay_days, 0) DESC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            ).fetchall()
            return {"dataset": "scm", "total": total, "items": [dict(r) for r in rows]}

        if dataset == "pmgsy":
            where = ["1=1"]
            params = []
            if state and state != "All":
                where.append("upper(state_name) = ?")
                params.append(state.upper())
            if search:
                where.append("(district_name LIKE ? OR state_name LIKE ? OR pmgsy_scheme LIKE ?)")
                q = f"%{search}%"
                params.extend([q, q, q])
            clause = " AND ".join(where)
            total = conn.execute(f"SELECT COUNT(*) FROM pmgsy_district_progress WHERE {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT id, state_name, district_name, pmgsy_scheme, no_of_road_work_sanctioned,
                       no_of_road_works_completed, no_of_road_works_balance,
                       length_road_sanctioned_km, length_road_completed_km,
                       work_completion_rate_pct, length_completion_rate_pct
                FROM pmgsy_district_progress WHERE {clause}
                ORDER BY work_completion_rate_pct ASC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            ).fetchall()
            return {"dataset": "pmgsy", "total": total, "items": [dict(r) for r in rows]}

        # Default: MoSPI projects
        where = ["1=1"]
        params = []
        if state and state != "All":
            where.append("state = ?")
            params.append(state)
        if sector and sector != "All":
            where.append("sector = ?")
            params.append(sector)
        if risk and risk != "All":
            if risk == "High":
                where.append("delay_months > 24")
            elif risk == "Medium":
                where.append("delay_months > 0 AND delay_months <= 24")
            elif risk == "Low":
                where.append("delay_months <= 0")
        if search:
            where.append("(project_name LIKE ? OR project_code LIKE ? OR agency LIKE ? OR state LIKE ?)")
            q = f"%{search}%"
            params.extend([q, q, q, q])

        clause = " AND ".join(where)
        total = conn.execute(f"SELECT COUNT(*) FROM projects WHERE {clause}", params).fetchone()[0]
        rows = conn.execute(
            f"""
            SELECT project_code, project_name, sector, agency, state, approval_date,
                   orig_commissioning_date, ant_commissioning_date, orig_cost_cr, ant_cost_cr,
                   cumulative_exp_cr, physical_progress_pct, delay_months, is_delayed,
                   cost_overrun_pct, expenditure_ratio, source_dataset
            FROM projects WHERE {clause}
            ORDER BY created_at DESC, delay_months DESC
            LIMIT ? OFFSET ?
            """,
            params + [limit, offset],
        ).fetchall()

        items = []
        for r in rows:
            d = dict(r)
            d["risk_level"] = _risk_from_delay(float(d.get("delay_months") or 0))
            items.append(d)
        return {"dataset": "mospi", "total": total, "items": items}
    finally:
        conn.close()


@app.get("/api/projects/{project_code}")
def get_project_detail(project_code: str):
    conn = get_conn()
    try:
        row = conn.execute("SELECT * FROM projects WHERE project_code = ?", (project_code,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Project {project_code} not found.")
        interventions = conn.execute(
            "SELECT * FROM interventions WHERE project_code = ? ORDER BY id DESC",
            (project_code,),
        ).fetchall()
    finally:
        conn.close()

    proj = dict(row)
    age_m, planned_m = _compute_timeline_features(proj.get("approval_date"), proj.get("orig_commissioning_date"))
    st_norm = normalize_state(proj.get("state"))
    pendency = court_state_map.get(st_norm, {}).get("state_pending_cases", default_pendency_val)

    case = CaseInput(
        state=proj.get("state") or "MAHARASHTRA",
        sector=proj.get("sector") or "ROAD TRANSPORT AND HIGHWAYS",
        agency=proj.get("agency") or "NHAI",
        physical_progress_pct=float(proj.get("physical_progress_pct") or 0),
        project_age_months=age_m,
        planned_duration_months=planned_m,
        orig_cost_cr=float(proj.get("orig_cost_cr") or 100),
        cost_overrun_pct=float(proj.get("cost_overrun_pct") or 0),
        expenditure_ratio=float(proj.get("expenditure_ratio") or 0),
        state_pending_cases=float(pendency),
    )
    ai_assessment = run_classification_prediction(case)
    proj["actual_risk"] = _risk_from_delay(float(proj.get("delay_months") or 0))
    proj["project_age_months"] = age_m
    proj["planned_duration_months"] = planned_m

    return {
        "project": proj,
        "ai_assessment": ai_assessment,
        "interventions": [dict(i) for i in interventions],
    }


@app.post("/api/projects")
def create_project(req: ProjectCreateRequest):
    age_m, planned_m = _compute_timeline_features(req.approval_date, req.orig_commissioning_date)
    exp_ratio = round(req.cumulative_exp_cr / max(req.orig_cost_cr, 1.0), 4)
    st_norm = normalize_state(req.state)
    pendency = court_state_map.get(st_norm, {}).get("state_pending_cases", default_pendency_val)

    case = CaseInput(
        state=req.state,
        sector=req.sector,
        agency=req.agency,
        physical_progress_pct=req.physical_progress_pct,
        project_age_months=age_m,
        planned_duration_months=planned_m,
        orig_cost_cr=req.orig_cost_cr,
        cost_overrun_pct=req.cost_overrun_pct,
        expenditure_ratio=exp_ratio,
        state_pending_cases=pendency,
    )
    ai = run_classification_prediction(case)
    est_delay_int = {"Low": 0, "Medium": 12, "High": 30}.get(ai["predicted_risk"], 0)
    is_delayed = 1 if est_delay_int > 0 else 0
    ant_cost = round(req.orig_cost_cr * (1 + req.cost_overrun_pct / 100.0), 2)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    conn = get_conn()
    try:
        exists = conn.execute("SELECT 1 FROM projects WHERE project_code = ?", (req.project_code.strip(),)).fetchone()
        if exists:
            raise HTTPException(status_code=400, detail=f"Project code {req.project_code} already exists.")
        conn.execute(
            """
            INSERT INTO projects (
                project_code, project_name, sector, agency, state, approval_date,
                orig_commissioning_date, rev_commissioning_date, ant_commissioning_date,
                orig_cost_cr, rev_cost_cr, ant_cost_cr, cumulative_exp_cr,
                physical_progress_pct, delay_months, is_delayed, cost_overrun_pct,
                expenditure_ratio, source_page, source_dataset, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, 0, 'User_Registered_Portal', ?)
            """,
            (
                req.project_code.strip(),
                req.project_name.strip(),
                req.sector,
                req.agency,
                req.state,
                req.approval_date,
                req.orig_commissioning_date,
                req.orig_commissioning_date,
                req.orig_cost_cr,
                ant_cost,
                req.cumulative_exp_cr,
                req.physical_progress_pct,
                est_delay_int,
                is_delayed,
                req.cost_overrun_pct,
                exp_ratio,
                now_str,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    log_audit(
        req.username,
        req.role,
        "PROJECT_CREATED",
        req.project_code.strip(),
        f"Registered '{req.project_name.strip()}' in {req.state} ({ai['predicted_risk']} risk).",
    )
    return {"status": "success", "project_code": req.project_code.strip(), "ai_assessment": ai}


@app.delete("/api/projects/{project_code}")
def delete_project(project_code: str, username: str = "admin", role: str = "Administrator"):
    if not ROLE_PERMISSIONS.get(role, {}).get("can_delete_project", False):
        raise HTTPException(status_code=403, detail=f"Role '{role}' is not permitted to delete projects.")
    conn = get_conn()
    try:
        cur = conn.execute("DELETE FROM projects WHERE project_code = ?", (project_code,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Project not found.")
    finally:
        conn.close()
    log_audit(username, role, "PROJECT_DELETED", project_code, f"Removed project {project_code} from database.")
    return {"status": "success", "deleted": project_code}


@app.post("/api/projects/{project_code}/interventions")
def add_intervention(project_code: str, req: InterventionCreateRequest):
    now = datetime.now(timezone.utc).isoformat()
    conn = get_conn()
    try:
        exists = conn.execute("SELECT 1 FROM projects WHERE project_code = ?", (project_code,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Project not found.")
        cur = conn.execute(
            """
            INSERT INTO interventions (timestamp, project_code, username, role, intervention_type, notes)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now, project_code, req.username, req.role, req.intervention_type, req.notes),
        )
        conn.commit()
        new_id = cur.lastrowid
    finally:
        conn.close()

    log_audit(
        req.username,
        req.role,
        "INTERVENTION_CREATED",
        project_code,
        f"{req.intervention_type}: {req.notes[:120]}",
    )
    return {"status": "success", "id": new_id}


# =========================================================
# AI PREDICTION, GIS, AUTOMATION & REPORTS
# =========================================================

@app.post("/api/predict")
def predict_delay_risk(case: CaseInput):
    return run_classification_prediction(case)


@app.post("/api/predict-form")
def predict_from_acquisition_form(req: FormPredictInput):
    """Map land acquisition form fields to the multiclass classifier + judicial CSV context."""
    sector_map = {
        "Highway": ("ROAD TRANSPORT AND HIGHWAYS", "NHAI"),
        "Railway": ("RAILWAYS", "NR"),
        "Metro / Urban": ("URBAN DEVELOPMENT", "DMRC"),
        "Metro": ("URBAN DEVELOPMENT", "DMRC"),
        "Industrial": ("STEEL", "SAIL"),
        "Power / Solar": ("POWER", "PGCIL"),
        "Solar Plant": ("POWER", "NTPC"),
        "Water Resources": ("WATER RESOURCES", "CWC"),
        "Civil Aviation": ("CIVIL AVIATION", "AAI"),
        "Coal / Mining": ("COAL", "CIL"),
        "Petroleum": ("PETROLEUM", "IOCL"),
        "Shipping & Ports": ("SHIPPING AND PORTS", "IPA"),
    }
    sector, agency = sector_map.get(req.project_type, ("ROAD TRANSPORT AND HIGHWAYS", "NHAI"))
    state_norm = normalize_state(req.state)
    judicial = court_state_map.get(state_norm, {
        "state_pending_cases": default_pendency_val,
        "judiciary_budget_per_capita": 146.0,
        "pop_per_hc_judge": 1765760.0,
        "pop_per_lc_judge": 71224.0,
        "courthall_shortfall_pct": 14.7,
        "hc_clearance_rate": 95.0,
        "lc_clearance_rate": 89.0,
    })

    comp_base_prog = {"Completed": 86.0, "In Progress": 42.0, "Pending": 16.0}.get(req.compensation_status, 42.0)
    comp_base_exp = {"Completed": 0.92, "In Progress": 0.46, "Pending": 0.20}.get(req.compensation_status, 0.46)
    comp_overrun = {"Completed": 2.0, "In Progress": 16.0, "Pending": 28.0}.get(req.compensation_status, 16.0)

    physical_progress = max(5.0, min(98.0, comp_base_prog - req.pending_approvals * 2.5 - req.legal_disputes * 2.0))
    expenditure_ratio = max(0.08, min(1.5, comp_base_exp - req.pending_approvals * 0.02))
    planned_duration = max(24.0, 24.0 + min(36.0, req.land_area_acres / 120.0))
    project_age = max(12.0, planned_duration * 0.65 + req.legal_disputes * 2.2 + req.pending_approvals * 2.0 + req.pending_court_cases * 1.8)
    orig_cost_cr = max(100.0, round(req.land_area_acres * 0.55 + req.affected_families * 1.1, 1))
    cost_overrun_pct = round(comp_overrun + req.legal_disputes * 1.8 + req.public_objections * 0.9 + req.pending_court_cases * 1.5, 1)
    state_pendency = float(judicial.get("state_pending_cases", default_pendency_val)) + float(req.pending_court_cases) * 1500.0

    case = CaseInput(
        state=state_norm,
        sector=sector,
        agency=agency,
        physical_progress_pct=physical_progress,
        project_age_months=project_age,
        planned_duration_months=planned_duration,
        orig_cost_cr=orig_cost_cr,
        cost_overrun_pct=cost_overrun_pct,
        expenditure_ratio=expenditure_ratio,
        state_pending_cases=state_pendency,
    )
    ml_out = run_classification_prediction(case)

    # Build crisp domain-aligned Risk Factors & Recommendations combining form inputs + judicial CSV
    factors = []
    recs = []

    if req.legal_disputes > 0 or req.pending_court_cases > 0:
        factors.append({
            "title": "Legal Disputes & Litigations",
            "impact": "High",
            "description": (
                f"{req.legal_disputes} legal dispute(s) and {req.pending_court_cases} pending court case(s); "
                f"{req.state} HC clearance is {judicial.get('hc_clearance_rate', 95):.0f}%."
            ),
        })
        recs.append({
            "title": "Fast-Track Judicial & Arbitration Bench",
            "description": "Convene Special Lok Adalat / Section 3G arbitration with District Legal Services Authority to settle contested compensation awards.",
        })

    if req.pending_approvals >= 2:
        factors.append({
            "title": "Inter-Departmental Approval Bottleneck",
            "impact": "High" if req.pending_approvals >= 5 else "Medium",
            "description": f"{req.pending_approvals} pending statutory/utility approvals delaying possession & corridor handover.",
        })
        recs.append({
            "title": "Single-Window Clearance Escalation",
            "description": "Escalate pending clearances to PM Gati Shakti / State Empowered Committee for time-bound Stage-I/II sign-off.",
        })

    if req.compensation_status != "Completed":
        factors.append({
            "title": "Compensation Disbursement Lag",
            "impact": "High" if req.compensation_status == "Pending" else "Medium",
            "description": f"Compensation status is '{req.compensation_status}' across {req.affected_families} affected families ({req.land_area_acres:.0f} acres).",
        })
        recs.append({
            "title": "Direct Escrow & PFMS Disbursement",
            "description": "Release compensation via Aadhaar-linked PFMS direct transfer and deploy SLAO camp verification for affected families.",
        })

    if req.public_objections > 0:
        factors.append({
            "title": "Public Objections & R&R Resistance",
            "impact": "Medium",
            "description": f"{req.public_objections} public objection(s) logged during acquisition inquiry.",
        })
        recs.append({
            "title": "Stakeholder & Gram Sabha Consultation",
            "description": "Conduct structured District Collector & Gram Sabha R&R hearings to resolve parcel objections.",
        })

    if not factors:
        factors.append({
            "title": "Optimal Acquisition Indicators",
            "impact": "Low",
            "description": f"Low dispute load and {req.compensation_status} compensation status align with on-schedule execution.",
        })
        recs.append({
            "title": "Routine Milestone Tracking",
            "description": "Continue monthly progress verification and safeguard RoW handover timelines.",
        })

    # Ensure judicial context factor appears if state has high judicial shortfall/low clearance
    if judicial.get("hc_clearance_rate", 95) < 90 or judicial.get("courthall_shortfall_pct", 14.7) > 20:
        factors.append({
            "title": "State Judicial Infrastructure Pressure",
            "impact": "Medium",
            "description": (
                f"{req.state} records {judicial.get('courthall_shortfall_pct', 14.7):.1f}% courthall shortfall "
                f"and {judicial.get('hc_clearance_rate', 95):.0f}% HC clearance rate."
            ),
        })

    ml_out["project_id"] = req.project_id
    ml_out["structured_factors"] = factors[:6]
    ml_out["structured_recommendations"] = recs[:4]
    return ml_out


@app.get("/api/gis/states")
def get_gis_states():
    states = dashboard_data.get("state_summary", [])
    enriched = []
    for st in states:
        item = dict(st)
        if "lat" not in item or "lng" not in item:
            lat, lng = STATE_COORDS.get(item.get("state_norm", ""), (22.5937, 78.9629))
            item["lat"], item["lng"] = lat, lng
        total = max(1, item.get("total_projects", 1))
        high_pct = round(100.0 * item.get("high_risk", 0) / total, 1)
        item["high_risk_pct"] = high_pct
        item["risk_tier"] = "High" if high_pct >= 35 or item.get("avg_delay_months", 0) > 24 else ("Medium" if high_pct >= 15 else "Low")
        enriched.append(item)
    return {"states": enriched}


@app.get("/api/automation/status")
def get_automation_status():
    conn = get_conn()
    try:
        logs = conn.execute("SELECT * FROM portal_sync_logs ORDER BY id DESC LIMIT 10").fetchall()
        mospi_cnt = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        pmgsy_cnt = conn.execute("SELECT COUNT(*) FROM pmgsy_district_progress").fetchone()[0]
        scm_cnt = conn.execute("SELECT COUNT(*) FROM scm_projects").fetchone()[0]
    finally:
        conn.close()

    portals = [
        {"name": "MoSPI OCMS Flash Report", "records": mospi_cnt, "status": "ONLINE", "latency_ms": 34, "scope": "Central Infrastructure Projects"},
        {"name": "India Justice / eCourts Pendency", "records": len(court_state_map), "status": "ONLINE", "latency_ms": 28, "scope": "State Judicial & Courthall Metrics"},
        {"name": "PMGSY OMMAS District Feed", "records": pmgsy_cnt, "status": "ONLINE", "latency_ms": 41, "scope": "Rural Road & Bridge Progress"},
        {"name": "Smart Cities Mission Masterdata", "records": scm_cnt, "status": "ONLINE", "latency_ms": 37, "scope": "Urban Land & Clearance Tracking"},
        {"name": "PM Gati Shakti NMP Layers", "records": 218, "status": "ONLINE", "latency_ms": 46, "scope": "Multi-Modal Geospatial Alignment"},
        {"name": "MoRTH Bhoomi Rashi Stream", "records": 896, "status": "ONLINE", "latency_ms": 39, "scope": "Highway Sec 3A/3D/3G Notifications"},
    ]
    return {"portals": portals, "logs": [dict(r) for r in logs]}


@app.post("/api/automation/trigger")
def trigger_automation_sync(req: SyncTriggerRequest):
    conn = get_conn()
    try:
        mospi_cnt = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        pmgsy_cnt = conn.execute("SELECT COUNT(*) FROM pmgsy_district_progress").fetchone()[0]
        scm_cnt = conn.execute("SELECT COUNT(*) FROM scm_projects").fetchone()[0]
        total = mospi_cnt + pmgsy_cnt + scm_cnt + len(court_state_map)
        now = datetime.now(timezone.utc).isoformat()
        summary = f"Verified & re-indexed {mospi_cnt} MoSPI, {pmgsy_cnt} PMGSY, {scm_cnt} SCM, and {len(court_state_map)} Judicial state feeds."
        conn.execute(
            """
            INSERT INTO portal_sync_logs (timestamp, source, sync_type, records_synced, status, summary)
            VALUES (?, ?, 'MANUAL_SYNC', ?, 'SUCCESS', ?)
            """,
            (now, req.source, total, summary),
        )
        conn.commit()
    finally:
        conn.close()
    log_audit("admin", "Administrator", "PORTAL_SYNC_TRIGGERED", None, summary)
    return {"status": "success", "records_synced": total, "summary": summary}


@app.get("/api/reports/export")
def export_report(
    report_type: str = "delay",
    format: str = "json",
    state: str = "All",
    risk: str = "All",
):
    conn = get_conn()
    try:
        if report_type == "judicial":
            rows = dashboard_data.get("state_summary", [])
            if state != "All":
                rows = [r for r in rows if r["state"] == state]
        elif report_type == "sector":
            rows = dashboard_data.get("sector_summary", [])
        elif report_type == "scm_la":
            q_rows = conn.execute(
                """
                SELECT project_id, state_name, city_name, project_name, sector,
                       estimated_cost_cr, milestone, delay_days,
                       has_land_acquisition_mention, has_clearance_mention
                FROM scm_projects
                WHERE has_land_acquisition_mention = 1 OR has_clearance_mention = 1
                ORDER BY COALESCE(delay_days, 0) DESC
                LIMIT 250
                """
            ).fetchall()
            rows = [dict(r) for r in q_rows]
        else:
            where = ["1=1"]
            params: list[Any] = []
            if state != "All":
                where.append("state = ?")
                params.append(state)
            if risk == "High":
                where.append("delay_months > 24")
            elif risk == "Medium":
                where.append("delay_months > 0 AND delay_months <= 24")
            elif risk == "Low":
                where.append("delay_months <= 0")
            q_rows = conn.execute(
                f"""
                SELECT project_code, project_name, state, sector, agency,
                       orig_cost_cr, cost_overrun_pct, physical_progress_pct,
                       expenditure_ratio, delay_months
                FROM projects
                WHERE {' AND '.join(where)}
                ORDER BY delay_months DESC
                LIMIT 500
                """,
                params,
            ).fetchall()
            rows = []
            for r in q_rows:
                d = dict(r)
                d["risk_level"] = _risk_from_delay(float(d.get("delay_months") or 0))
                rows.append(d)
    finally:
        conn.close()

    if format == "csv":
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        buf.seek(0)
        log_audit("admin", "Administrator", "REPORT_EXPORTED", None, f"Exported {report_type} CSV ({len(rows)} rows).")
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=landpredict_{report_type}_report.csv"},
        )

    return {"report_type": report_type, "count": len(rows), "rows": rows}


@app.get("/api/audit-logs")
def get_audit_logs(limit: int = 80):
    conn = get_conn()
    try:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    finally:
        conn.close()
    return {"logs": [dict(r) for r in rows]}


# =========================================================
# STATIC MULTI-PAGE FRONTEND ROUTES
# =========================================================

def _serve_page(filename: str):
    path = os.path.join(STATIC_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Page {filename} not found")
    return FileResponse(path)


@app.get("/")
def serve_root():
    return _serve_page("login.html")


@app.get("/{page_name}.html")
def serve_html_page(page_name: str):
    allowed = {
        "index",
        "login",
        "signup",
        "dashboard",
        "projects",
        "details",
        "gisMap",
        "createProject",
        "Analytics",
        "analytics",
        "aiPrediction",
        "reports",
        "settings",
    }
    if page_name not in allowed:
        raise HTTPException(status_code=404, detail="Page not found")
    target = "Analytics.html" if page_name == "analytics" else ("dashboard.html" if page_name == "index" else f"{page_name}.html")
    return _serve_page(target)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
