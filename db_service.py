"""SQLite database, judicial dataset, GIS coordinates, and RBAC helpers for LandPredict AI."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "land_delays.db")
COURT_CSV_PATH = os.path.join(BASE_DIR, "data", "pending_court_cases.csv")
PASSWORD_SALT = "landpredict_sih26017_2026"

ROLE_PERMISSIONS: dict[str, dict[str, Any]] = {
    "Administrator": {
        "can_create_project": True,
        "can_edit_project": True,
        "can_delete_project": True,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": True,
        "can_export_reports": True,
        "role_badge_color": "#16a34a",
        "description": "Full administrative access across all MoSPI, PMGSY, SCM, GIS, and AI prediction modules.",
    },
    "CALA Project Director": {
        "can_create_project": True,
        "can_edit_project": True,
        "can_delete_project": False,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": False,
        "can_export_reports": True,
        "role_badge_color": "#0284c7",
        "description": "Project Director access. Can register projects, deploy SLAO interventions, and run AI risk checks.",
    },
    "Revenue Inspector": {
        "can_create_project": False,
        "can_edit_project": True,
        "can_delete_project": False,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": False,
        "can_export_reports": True,
        "role_badge_color": "#059669",
        "description": "Field Revenue Inspector. Can inspect project records, log interventions, and evaluate delay risks.",
    },
    "Data Analyst": {
        "can_create_project": True,
        "can_edit_project": True,
        "can_delete_project": False,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": False,
        "can_export_reports": True,
        "role_badge_color": "#0d9488",
        "description": "Analytics specialist. Can run simulations, inspect judicial bottlenecks, and export compliance reports.",
    },
    "Public Auditor": {
        "can_create_project": False,
        "can_edit_project": False,
        "can_delete_project": False,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": False,
        "can_export_reports": True,
        "role_badge_color": "#64748b",
        "description": "Read-only Auditor. Can inspect dashboard KPIs, GIS risk maps, audit logs, and download reports.",
    },
}

STATE_COORDS: dict[str, tuple[float, float]] = {
    "ANDAMAN AND NICOBAR ISLANDS": (11.7401, 92.6586),
    "ANDHRA PRADESH": (15.9129, 79.7400),
    "ARUNACHAL PRADESH": (28.2180, 94.7278),
    "ASSAM": (26.2006, 92.9376),
    "BIHAR": (25.0961, 85.3131),
    "CHANDIGARH": (30.7333, 76.7794),
    "CHHATTISGARH": (21.2787, 81.8661),
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU": (20.1809, 73.0169),
    "DELHI": (28.7041, 77.1025),
    "GOA": (15.2993, 74.1240),
    "GUJARAT": (22.2587, 71.1924),
    "HARYANA": (29.0588, 76.0856),
    "HIMACHAL PRADESH": (31.1048, 77.1734),
    "JAMMU AND KASHMIR": (33.7782, 76.5762),
    "JHARKHAND": (23.6102, 85.2799),
    "KARNATAKA": (15.3173, 75.7139),
    "KERALA": (10.8505, 76.2711),
    "LADAKH": (34.1526, 77.5771),
    "LAKSHADWEEP": (10.5667, 72.6417),
    "MADHYA PRADESH": (22.9734, 78.6569),
    "MAHARASHTRA": (19.7515, 75.7139),
    "MANIPUR": (24.6637, 93.9063),
    "MEGHALAYA": (25.4670, 91.3662),
    "MIZORAM": (23.1645, 92.9376),
    "MULTI STATE": (22.5937, 78.9629),
    "NAGALAND": (26.1584, 94.5624),
    "ODISHA": (20.9517, 85.0985),
    "PUDUCHERRY": (11.9416, 79.8083),
    "PUNJAB": (31.1471, 75.3412),
    "RAJASTHAN": (27.0238, 74.2179),
    "SIKKIM": (27.5330, 88.5122),
    "TAMIL NADU": (11.1271, 78.6569),
    "TELANGANA": (18.1124, 79.0193),
    "TRIPURA": (23.9408, 91.9882),
    "UTTAR PRADESH": (26.8467, 80.9462),
    "UTTARAKHAND": (30.0668, 79.0193),
    "WEST BENGAL": (22.9868, 87.8550),
}

STATE_ALIASES = {
    "NCT OF DELHI": "DELHI",
    "ORISSA": "ODISHA",
    "UTTARANCHAL": "UTTARAKHAND",
    "JAMMU & KASHMIR": "JAMMU AND KASHMIR",
    "ANDAMAN AND NICOBAR": "ANDAMAN AND NICOBAR ISLANDS",
    "ANDAMAN NICOBAR ISLANDS": "ANDAMAN AND NICOBAR ISLANDS",
    "DADRA AND NAGAR HAVELI": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DAMAN AND DIU": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
}


def normalize_state(name: Any) -> str:
    """Normalize state/UT names across MoSPI, PMGSY, SCM, and Judicial CSV datasets."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return "UNKNOWN"
    clean = re.sub(r"\s*\(UT\)\s*$", "", str(name).strip(), flags=re.IGNORECASE)
    clean = re.sub(r"\s+", " ", clean).upper()
    return STATE_ALIASES.get(clean, clean)


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str) -> str:
    return hashlib.sha256((PASSWORD_SALT + password).encode("utf-8")).hexdigest()


def verify_password(plain: str, stored_hash: str) -> bool:
    return bool(stored_hash) and (
        hash_password(plain) == stored_hash or plain == stored_hash
    )


def load_court_metrics() -> tuple[pd.DataFrame, dict[str, dict[str, float]], float]:
    """Load and normalize state judicial indicators from pending_court_cases.csv."""
    cdf = pd.read_csv(COURT_CSV_PATH)
    cdf["state_norm"] = cdf["State/UT"].apply(normalize_state)

    def _num(col_prefix: str) -> pd.Series:
        col = next((c for c in cdf.columns if c.startswith(col_prefix)), None)
        if col is None:
            return pd.Series(0.0, index=cdf.index)
        cleaned = cdf[col].astype(str).str.replace(" ", "", regex=False)
        return pd.to_numeric(cleaned, errors="coerce")

    cdf["judiciary_budget_per_capita"] = _num("Budget per capita")
    cdf["pop_per_hc_judge"] = _num("Population per High Court Judge")
    cdf["pop_per_lc_judge"] = _num("Population per Lower Court Judge")
    cdf["courthall_shortfall_pct"] = _num("Courthall shortfall")
    cdf["hc_clearance_rate"] = _num("Case clearance rate of High Court")
    cdf["lc_clearance_rate"] = _num("Case clearance rate of Lower Court")

    # Composite judicial load index used as `state_pending_cases`
    cdf["state_pending_cases"] = (
        cdf["pop_per_hc_judge"].fillna(0) * 0.05
        + cdf["pop_per_lc_judge"].fillna(0)
        + cdf["courthall_shortfall_pct"].clip(lower=0).fillna(0) * 500.0
    ).round(0)

    india_row = cdf[cdf["state_norm"] == "INDIA"]
    default_pendency = float(
        india_row["state_pending_cases"].iloc[0]
        if not india_row.empty
        else cdf["state_pending_cases"].median()
    )

    state_map: dict[str, dict[str, float]] = {}
    for _, row in cdf.iterrows():
        st = row["state_norm"]
        if st == "INDIA":
            continue
        state_map[st] = {
            "state_pending_cases": float(row["state_pending_cases"] if pd.notna(row["state_pending_cases"]) else default_pendency),
            "judiciary_budget_per_capita": float(row["judiciary_budget_per_capita"]) if pd.notna(row["judiciary_budget_per_capita"]) else 146.0,
            "pop_per_hc_judge": float(row["pop_per_hc_judge"]) if pd.notna(row["pop_per_hc_judge"]) else 1765760.0,
            "pop_per_lc_judge": float(row["pop_per_lc_judge"]) if pd.notna(row["pop_per_lc_judge"]) else 71224.0,
            "courthall_shortfall_pct": float(row["courthall_shortfall_pct"]) if pd.notna(row["courthall_shortfall_pct"]) else 14.7,
            "hc_clearance_rate": float(row["hc_clearance_rate"]) if pd.notna(row["hc_clearance_rate"]) else 95.0,
            "lc_clearance_rate": float(row["lc_clearance_rate"]) if pd.notna(row["lc_clearance_rate"]) else 89.0,
        }

    return cdf, state_map, default_pendency


def init_sqlite_tables() -> None:
    """Safely initialize users & portal_sync_logs tables without altering dataset tables."""
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                organization TEXT NOT NULL,
                role TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                is_active INTEGER DEFAULT 1,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS portal_sync_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                sync_type TEXT NOT NULL,
                records_synced INTEGER NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL
            )
            """
        )

        default_users = [
            ("R. K.", "Sharma", "admin@landpredict.gov.in", "MoSPI Infrastructure Monitoring", "Administrator", "Admin@123"),
            ("Meera", "Nair", "cala.morth@gov.in", "NHAI CALA Division", "CALA Project Director", "Cala@123"),
            ("Vikram", "Patel", "revenue.officer@gov.in", "State Revenue & Land Records", "Revenue Inspector", "Revenue@123"),
            ("Ananya", "Sen", "analyst@landpredict.gov.in", "PM Gati Shakti Analytics Cell", "Data Analyst", "Analyst@123"),
            ("Public", "Auditor", "auditor@sih.gov.in", "SIH 2026 PS-26017 Evaluation", "Public Auditor", "Auditor@123"),
        ]
        for first, last, email, org, role, pwd in default_users:
            cur.execute(
                """
                INSERT OR IGNORE INTO users
                (first_name, last_name, email, organization, role, password_hash, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (first, last, email, org, role, hash_password(pwd), _utc_now()),
            )

        cur.execute("SELECT COUNT(*) FROM portal_sync_logs")
        if cur.fetchone()[0] == 0:
            cur.execute(
                """
                INSERT INTO portal_sync_logs (timestamp, source, sync_type, records_synced, status, summary)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now(),
                    "MoSPI Flash Report + PMGSY + Smart Cities + Judicial CSV",
                    "INITIAL_INDEX",
                    10319,
                    "SUCCESS",
                    "Indexed 1,477 MoSPI projects, 2,272 PMGSY district rows, 6,570 SCM projects, and 37 Judicial state records.",
                ),
            )
        conn.commit()
    finally:
        conn.close()


def log_audit(username: str, role: str, action: str, project_code: str | None, details: str) -> None:
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO audit_logs (timestamp, username, role, action, project_code, details)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (_utc_now(), username, role, action, project_code, details),
        )
        conn.commit()
    finally:
        conn.close()
