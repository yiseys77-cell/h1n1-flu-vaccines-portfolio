"""
Phase 1: Data Audit, Schema Modeling, SQLite Pipeline & Excel Summary Workbook
Dataset: H1N1_Flu_Vaccines.csv (26,707 respondents x 38 columns)
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "H1N1_Flu_Vaccines.csv"
DB_PATH = ROOT / "data" / "processed" / "h1n1_flu.db"
CLEAN_CSV = ROOT / "data" / "processed" / "h1n1_flu_cleaned.csv"
BI_DIR = ROOT / "data" / "processed" / "bi_exports"
EXCEL_PATH = ROOT / "data" / "processed" / "h1n1_audit_and_summary.xlsx"
SQL_CLEAN = ROOT / "sql" / "01_schema_and_cleaning.sql"
SQL_VIEWS = ROOT / "sql" / "02_analytical_views.sql"
METRICS_JSON = ROOT / "outputs" / "metrics" / "phase1_audit.json"

VIEWS_TO_EXPORT = [
    "vw_kpi_overview",
    "vw_dual_uptake_matrix",
    "vw_doctor_recommendation",
    "vw_high_risk_no_recc",
    "vw_perceptions_summary",
    "vw_behavioral_index",
    "vw_health_worker_comparison",
    "vw_insurance_coverage",
    "vw_chronic_conditions",
    "vw_demographics_equity",
    "vw_region_msa_summary",
]


def build_missingness_audit(df: pd.DataFrame, field_groups: pd.DataFrame) -> pd.DataFrame:
    """Compute missingness counts, rates, unique counts, and target-rate drift when missing."""
    group_map = field_groups.set_index("column_name")["logical_group"].to_dict()
    strat_map = field_groups.set_index("column_name")["missing_strategy"].to_dict()

    rows = []
    for col in df.columns:
        miss_mask = df[col].isna()
        miss_n = int(miss_mask.sum())
        miss_pct = round(100.0 * miss_n / len(df), 2)
        h1n1_when_miss = round(100.0 * df.loc[miss_mask, "h1n1_vaccine"].mean(), 2) if miss_n > 0 else None
        h1n1_when_obs = round(100.0 * df.loc[~miss_mask, "h1n1_vaccine"].mean(), 2) if miss_n < len(df) else None
        seas_when_miss = round(100.0 * df.loc[miss_mask, "seasonal_vaccine"].mean(), 2) if miss_n > 0 else None
        seas_when_obs = round(100.0 * df.loc[~miss_mask, "seasonal_vaccine"].mean(), 2) if miss_n < len(df) else None

        if miss_pct == 0:
            bucket = "Complete (0%)"
        elif miss_pct < 5:
            bucket = "Low (<5%)"
        elif miss_pct < 20:
            bucket = "Moderate (5-20%)"
        else:
            bucket = "High (>20%)"

        rows.append(
            {
                "column_name": col,
                "logical_group": group_map.get(col, "Other"),
                "dtype": str(df[col].dtype),
                "unique_non_null": int(df[col].nunique(dropna=True)),
                "missing_count": miss_n,
                "missing_pct": miss_pct,
                "missing_bucket": bucket,
                "h1n1_rate_when_missing_pct": h1n1_when_miss,
                "h1n1_rate_when_observed_pct": h1n1_when_obs,
                "seasonal_rate_when_missing_pct": seas_when_miss,
                "seasonal_rate_when_observed_pct": seas_when_obs,
                "missing_strategy": strat_map.get(col, ""),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_pct", "column_name"], ascending=[False, True])


def write_excel_workbook(audit_df: pd.DataFrame, view_dfs: dict[str, pd.DataFrame], path: Path) -> None:
    """Export a clean, formatted Excel audit and summary workbook."""
    wb = Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill(start_color="0F4C5C", end_color="0F4C5C", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)

    def add_sheet(title: str, df: pd.DataFrame) -> None:
        ws = wb.create_sheet(title=title[:31])
        cols = list(df.columns)
        for ci, col in enumerate(cols, 1):
            cell = ws.cell(row=1, column=ci, value=col)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for ri, row in enumerate(df.itertuples(index=False, name=None), 2):
            for ci, val in enumerate(row, 1):
                if pd.isna(val):
                    clean_val = None
                elif isinstance(val, (np.integer,)):
                    clean_val = int(val)
                elif isinstance(val, (np.floating,)):
                    clean_val = float(val)
                else:
                    clean_val = val
                cell = ws.cell(row=ri, column=ci, value=clean_val)
                cell.font = body_font

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{len(df) + 1}"
        ws.row_dimensions[1].height = 24
        for ci, col in enumerate(cols, 1):
            max_len = max([len(str(col))] + [len(str(x)) for x in df[col].head(50).fillna("")])
            ws.column_dimensions[get_column_letter(ci)].width = min(max(max_len + 3, 12), 42)

    add_sheet("KPI_Overview", view_dfs["vw_kpi_overview"])
    add_sheet("Missingness_Audit", audit_df)
    add_sheet("Dual_Uptake", view_dfs["vw_dual_uptake_matrix"])
    add_sheet("Doctor_Rec", view_dfs["vw_doctor_recommendation"])
    add_sheet("HighRisk_NoRec", view_dfs["vw_high_risk_no_recc"])
    add_sheet("Perceptions", view_dfs["vw_perceptions_summary"])
    add_sheet("Behaviors", view_dfs["vw_behavioral_index"])
    add_sheet("Health_Workers", view_dfs["vw_health_worker_comparison"])
    add_sheet("Insurance", view_dfs["vw_insurance_coverage"])
    add_sheet("Chronic_Cond", view_dfs["vw_chronic_conditions"])
    add_sheet("Demographics", view_dfs["vw_demographics_equity"])
    add_sheet("Region_MSA", view_dfs["vw_region_msa_summary"])

    wb.save(path)


def main() -> None:
    BI_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw data from {RAW_CSV}...")
    raw_df = pd.read_csv(RAW_CSV)

    # Structural integrity checks
    assert len(raw_df) == 26707, f"Expected 26707 rows, got {len(raw_df)}"
    assert raw_df.shape[1] == 38, f"Expected 38 cols, got {raw_df.shape[1]}"
    dup_pk = int(raw_df["respondent_id"].duplicated().sum())
    dup_rows = int(raw_df.drop(columns=["respondent_id"]).duplicated().sum())
    target_nulls = raw_df[["h1n1_vaccine", "seasonal_vaccine"]].isna().sum().to_dict()

    # Check doctor_recc missingness alignment
    dr_h_miss = raw_df["doctor_recc_h1n1"].isna()
    dr_s_miss = raw_df["doctor_recc_seasonal"].isna()
    dr_both_identical = bool((dr_h_miss == dr_s_miss).all())

    # Check how many rows would be lost if blindly dropping health_insurance / industry / occupation
    rows_complete_all_3 = int(raw_df.dropna(subset=["health_insurance", "employment_industry", "employment_occupation"]).shape[0])
    rows_complete_any = int(raw_df.dropna().shape[0])

    # Load into SQLite & execute SQL scripts
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    raw_df.to_sql("raw_flu_survey", conn, index=False, if_exists="replace")
    conn.executescript(SQL_CLEAN.read_text(encoding="utf-8"))
    conn.executescript(SQL_VIEWS.read_text(encoding="utf-8"))
    conn.commit()

    # Pull cleaned table and metadata
    clean_df = pd.read_sql_query("SELECT * FROM fact_flu_survey_clean ORDER BY respondent_id", conn)
    field_groups = pd.read_sql_query("SELECT * FROM dim_field_groups", conn)
    assert len(clean_df) == len(raw_df), "Row count mismatch after SQL cleaning!"

    clean_df.to_csv(CLEAN_CSV, index=False)

    # Export all SQL views for BI tools
    view_dfs: dict[str, pd.DataFrame] = {}
    for v in VIEWS_TO_EXPORT:
        vdf = pd.read_sql_query(f"SELECT * FROM {v}", conn)
        vdf.to_csv(BI_DIR / f"{v}.csv", index=False)
        view_dfs[v] = vdf

    # Build & save missingness audit table (also persist to SQLite)
    audit_df = build_missingness_audit(raw_df, field_groups)
    audit_df.to_sql("stg_missingness_audit", conn, index=False, if_exists="replace")
    audit_df.to_csv(BI_DIR / "stg_missingness_audit.csv", index=False)
    conn.close()

    # Write formatted Excel workbook
    write_excel_workbook(audit_df, view_dfs, EXCEL_PATH)

    # Summarize missingness & audit metrics to JSON
    summary = {
        "rows": int(len(raw_df)),
        "columns": int(raw_df.shape[1]),
        "duplicate_respondent_id": dup_pk,
        "duplicate_feature_rows": dup_rows,
        "target_nulls": {k: int(v) for k, v in target_nulls.items()},
        "rows_if_drop_all_nulls": rows_complete_any,
        "pct_lost_if_drop_all_nulls": round(100.0 * (1 - rows_complete_any / len(raw_df)), 2),
        "rows_complete_ins_ind_occ": rows_complete_all_3,
        "pct_lost_if_drop_ins_ind_occ": round(100.0 * (1 - rows_complete_all_3 / len(raw_df)), 2),
        "doctor_recc_missing_identical": dr_both_identical,
        "doctor_recc_missing_count": int(dr_h_miss.sum()),
        "doctor_recc_missing_pct": round(100.0 * dr_h_miss.mean(), 2),
        "census_msa_standardized": {
            "MSA, Not Principle  City": "MSA, Not Principal City",
            "MSA, Principle City": "MSA, Principal City",
        },
        "kpi_overview": view_dfs["vw_kpi_overview"].iloc[0].to_dict(),
        "dual_uptake_matrix": view_dfs["vw_dual_uptake_matrix"].to_dict(orient="records"),
        "missingness_top10": audit_df.head(10).to_dict(orient="records"),
    }
    METRICS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PHASE 1 COMPLETE ===")
    print(f"SQLite DB: {DB_PATH}")
    print(f"Cleaned CSV: {CLEAN_CSV} ({len(clean_df):,} rows x {clean_df.shape[1]} cols)")
    print(f"Excel Workbook: {EXCEL_PATH}")
    print(f"Rows kept if naive dropna() across all columns: {rows_complete_any:,} ({summary['pct_lost_if_drop_all_nulls']}% LOST!)")
    print(f"Rows kept if dropping missing ins/ind/occ: {rows_complete_all_3:,} ({summary['pct_lost_if_drop_ins_ind_occ']}% LOST!)")
    print(f"Doctor recc H1N1 & Seasonal missingness identical? {dr_both_identical} ({summary['doctor_recc_missing_count']:,} rows, {summary['doctor_recc_missing_pct']}%)")
    print("\nKPI Overview:")
    print(view_dfs["vw_kpi_overview"].to_string(index=False))
    print("\nTop 10 Missingness Columns (with target-rate drift!):")
    print(audit_df[["column_name", "missing_count", "missing_pct", "h1n1_rate_when_missing_pct", "h1n1_rate_when_observed_pct"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
