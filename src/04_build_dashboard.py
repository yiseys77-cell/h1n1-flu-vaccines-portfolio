"""
Phase 4: Build Interactive 3-Page Public-Health Dashboard (Self-Contained HTML)
+ High-Resolution Executive PNG Exports (3 pages) + Combined 3-Page PDF
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV = ROOT / "data" / "processed" / "h1n1_flu_cleaned.csv"
EDA_JSON = ROOT / "outputs" / "metrics" / "phase2_eda.json"
ML_JSON = ROOT / "outputs" / "metrics" / "phase3_modeling.json"
DASH_DIR = ROOT / "dashboard"

# Cohesive palette
C_H1N1 = "#0F4C5C"
C_SEAS = "#D97706"
C_BOTH = "#2A9D8F"
C_ALERT = "#C2410C"
C_SLATE = "#64748B"
C_LIGHT = "#F1F5F9"
C_BORDER = "#CBD5E1"
C_TEXT = "#0F172A"

plt.rcParams.update(
    {
        "figure.facecolor": "#F8FAFC",
        "axes.facecolor": "white",
        "axes.edgecolor": C_BORDER,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
    }
)


def encode_compact_dataset(df: pd.DataFrame) -> dict:
    """Encode all 26,707 rows into compact integer tuples for instant offline JS filtering."""
    def make_dict(series: pd.Series, order: list[str] | None = None) -> tuple[list[str], list[int]]:
        vals = series.fillna("Missing").astype(str)
        if order is not None:
            cats = [c for c in order if c in set(vals)] + sorted(set(vals) - set(order))
        else:
            cats = sorted(vals.unique().tolist())
        idx_map = {c: i for i, c in enumerate(cats)}
        return cats, [idx_map[v] for v in vals]

    age_order = ["18 - 34 Years", "35 - 44 Years", "45 - 54 Years", "55 - 64 Years", "65+ Years"]
    edu_order = ["< 12 Years", "12 Years", "Some College", "College Graduate", "Unknown / Not Reported"]
    inc_order = ["Below Poverty", "<= $75,000, Above Poverty", "> $75,000", "Unknown / Not Reported"]
    ins_order = ["Insured", "Uninsured", "Unknown / Not Reported"]
    chr_order = ["Yes", "No", "Unknown / Not Reported"]
    recc_order = ["Yes", "No", "Missing / Not Reported"]
    hw_order = ["Healthcare Worker", "Non-Healthcare Worker", "Unknown / Not Reported"]
    msa_order = ["MSA, Principal City", "MSA, Not Principal City", "Non-MSA"]

    d_age, c_age = make_dict(df["age_group"], age_order)
    d_reg, c_reg = make_dict(df["hhs_geo_region"])
    d_inc, c_inc = make_dict(df["income_poverty"], inc_order)
    d_ins, c_ins = make_dict(df["health_insurance_label"], ins_order)
    d_chr, c_chr = make_dict(df["chronic_med_condition_label"], chr_order)
    d_kid, c_kid = make_dict(df["child_under_6_months_label"], chr_order)
    d_edu, c_edu = make_dict(df["education"], edu_order)
    d_race, c_race = make_dict(df["race"])
    d_sex, c_sex = make_dict(df["sex"])
    d_msa, c_msa = make_dict(df["census_msa"], msa_order)
    d_rh, c_rh = make_dict(df["doctor_recc_h1n1_label"], recc_order)
    d_rs, c_rs = make_dict(df["doctor_recc_seasonal_label"], recc_order)
    d_hw, c_hw = make_dict(df["health_worker_label"], hw_order)

    def int_or_0(series: pd.Series) -> list[int]:
        return [0 if pd.isna(v) else int(v) for v in series]

    h1n1 = [int(v) for v in df["h1n1_vaccine"]]
    seas = [int(v) for v in df["seasonal_vaccine"]]
    oe_h = int_or_0(df["opinion_h1n1_vacc_effective"])
    or_h = int_or_0(df["opinion_h1n1_risk"])
    os_h = int_or_0(df["opinion_h1n1_sick_from_vacc"])
    oe_s = int_or_0(df["opinion_seas_vacc_effective"])
    or_s = int_or_0(df["opinion_seas_risk"])
    os_s = int_or_0(df["opinion_seas_sick_from_vacc"])
    beh_idx = [int(v) if int(a) == 7 else -1 for v, a in zip(df["behavioral_index_raw"], df["behavioral_answered_cnt"])]

    # Column-oriented compact arrays (far smaller JSON than array of dicts!)
    return {
        "n": int(len(df)),
        "labels": {
            "age": d_age,
            "reg": d_reg,
            "inc": d_inc,
            "ins": d_ins,
            "chr": d_chr,
            "kid": d_kid,
            "edu": d_edu,
            "race": d_race,
            "sex": d_sex,
            "msa": d_msa,
            "rh": d_rh,
            "rs": d_rs,
            "hw": d_hw,
        },
        "cols": {
            "h": h1n1, "s": seas,
            "age": c_age, "reg": c_reg, "inc": c_inc, "ins": c_ins, "chr": c_chr, "kid": c_kid,
            "edu": c_edu, "race": c_race, "sex": c_sex, "msa": c_msa,
            "rh": c_rh, "rs": c_rs, "hw": c_hw,
            "oeh": oe_h, "orh": or_h, "osh": os_h,
            "oes": oe_s, "ors": or_s, "oss": os_s,
            "beh": beh_idx,
        },
    }


def build_html_dashboard(data_payload: dict, ml_summary: dict, out_path: Path) -> None:
    h_best = ml_summary["h1n1_vaccine"]["best_model"]
    s_best = ml_summary["seasonal_vaccine"]["best_model"]
    h_row = next(r for r in ml_summary["h1n1_vaccine"]["models"] if r["model"] == h_best)
    s_row = next(r for r in ml_summary["seasonal_vaccine"]["models"] if r["model"] == s_best)
    ml_meta = {
        "h1n1": {"model": h_best, "roc": h_row["test_roc_auc"], "pr": h_row["test_pr_auc"], "f1": h_row["test_f1_tuned"], "thr": h_row["tuned_threshold"]},
        "seas": {"model": s_best, "roc": s_row["test_roc_auc"], "pr": s_row["test_pr_auc"], "f1": s_row["test_f1_tuned"], "thr": s_row["tuned_threshold"]},
    }

    data_json = json.dumps(data_payload, separators=(",", ":"))
    ml_json = json.dumps(ml_meta)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>H1N1 & Seasonal Flu Vaccine Uptake — Public Health Dashboard</title>
<style>
  :root {{
    --bg: #F3F6F8;
    --surface: #FFFFFF;
    --surface-alt: #F8FAFC;
    --border: #DCE3E9;
    --text: #0F172A;
    --muted: #52606D;
    --h1n1: #0F4C5C;
    --h1n1-soft: #E0F0F4;
    --seas: #D97706;
    --seas-soft: #FEF3C7;
    --both: #2A9D8F;
    --alert: #C2410C;
    --slate: #64748B;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    --radius: 12px;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  header {{
    background: #0B3641;
    color: #FFFFFF;
    padding: 16px 28px 0;
    position: sticky;
    top: 0;
    z-index: 50;
    box-shadow: 0 2px 10px rgba(0,0,0,0.12);
  }}
  .header-top {{
    max-width: 1400px;
    margin: 0 auto;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 12px;
  }}
  .brand h1 {{
    margin: 0;
    font-size: 1.28rem;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .brand p {{
    margin: 2px 0 0;
    font-size: 0.82rem;
    color: #BFD7DE;
  }}
  .sample-pill {{
    background: rgba(255,255,255,0.13);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 999px;
    padding: 5px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    color: #F0F9FB;
  }}
  .tabs {{
    max-width: 1400px;
    margin: 0 auto;
    display: flex;
    gap: 6px;
  }}
  .tab-btn {{
    appearance: none;
    background: transparent;
    color: #BFD7DE;
    border: none;
    border-bottom: 3px solid transparent;
    padding: 10px 18px;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .tab-btn:hover {{ color: #FFFFFF; background: rgba(255,255,255,0.06); border-radius: 6px 6px 0 0; }}
  .tab-btn.active {{ color: #FFFFFF; border-bottom-color: #F59E0B; }}

  .container {{
    max-width: 1400px;
    margin: 0 auto;
    padding: 18px 28px 40px;
  }}
  .filter-bar {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 12px 16px;
    display: grid;
    grid-template-columns: repeat(5, minmax(145px, 1fr)) auto;
    gap: 12px;
    align-items: end;
    margin-bottom: 18px;
  }}
  @media (max-width: 1050px) {{
    .filter-bar {{ grid-template-columns: repeat(2, 1fr); }}
  }}
  .filter-group label {{
    display: block;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .filter-group select {{
    width: 100%;
    padding: 7px 10px;
    border: 1px solid var(--border);
    border-radius: 7px;
    font-size: 0.84rem;
    background: var(--surface-alt);
    color: var(--text);
    cursor: pointer;
  }}
  .reset-btn {{
    padding: 8px 14px;
    background: var(--h1n1-soft);
    color: var(--h1n1);
    border: 1px solid #B6D7DF;
    border-radius: 7px;
    font-weight: 600;
    font-size: 0.82rem;
    cursor: pointer;
    white-space: nowrap;
  }}
  .reset-btn:hover {{ background: #CDE6EC; }}

  .page {{ display: none; }}
  .page.active {{ display: block; }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    margin-bottom: 18px;
  }}
  @media (max-width: 1050px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid var(--h1n1);
    border-radius: var(--radius);
    padding: 14px 16px;
    box-shadow: var(--shadow);
  }}
  .kpi-card.seas {{ border-top-color: var(--seas); }}
  .kpi-card.both {{ border-top-color: var(--both); }}
  .kpi-card.neutral {{ border-top-color: var(--slate); }}
  .kpi-card.alert {{ border-top-color: var(--alert); }}
  .kpi-label {{
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }}
  .kpi-value {{
    font-size: 1.75rem;
    font-weight: 800;
    margin: 4px 0 2px;
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{ font-size: 0.79rem; color: var(--muted); }}

  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }}
  .grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-bottom: 16px;
  }}
  .grid-2-wide {{
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 16px;
    margin-bottom: 16px;
  }}
  @media (max-width: 1000px) {{
    .grid-2, .grid-3, .grid-2-wide {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    box-shadow: var(--shadow);
  }}
  .card-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
    flex-wrap: wrap;
  }}
  .card-title {{
    margin: 0;
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--text);
  }}
  .card-subtitle {{
    margin: 2px 0 0;
    font-size: 0.79rem;
    color: var(--muted);
  }}
  .legend {{
    display: flex;
    gap: 12px;
    font-size: 0.76rem;
    color: var(--muted);
    align-items: center;
  }}
  .dot {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
  }}
  .pill-toggle {{
    display: inline-flex;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 2px;
  }}
  .pill-toggle button {{
    border: none;
    background: transparent;
    padding: 4px 10px;
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--muted);
    border-radius: 6px;
    cursor: pointer;
  }}
  .pill-toggle button.active {{
    background: var(--h1n1);
    color: #fff;
  }}

  /* Bar Chart Components */
  .bar-list {{ display: flex; flex-direction: column; gap: 9px; }}
  .bar-row {{
    display: grid;
    grid-template-columns: 150px 1fr 56px;
    gap: 10px;
    align-items: center;
    font-size: 0.82rem;
  }}
  .bar-row.compact {{ grid-template-columns: 128px 1fr 48px; gap: 8px; font-size: 0.79rem; }}
  .bar-label {{ color: var(--text); font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .bar-track {{
    background: #EDF2F6;
    height: 18px;
    border-radius: 4px;
    position: relative;
    overflow: hidden;
  }}
  .bar-track-dual {{
    display: flex;
    flex-direction: column;
    gap: 3px;
  }}
  .bar-track-thin {{
    background: #EDF2F6;
    height: 11px;
    border-radius: 3px;
    position: relative;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 3px;
    transition: width 0.28s ease;
  }}
  .bar-val {{ font-weight: 700; text-align: right; font-variant-numeric: tabular-nums; font-size: 0.79rem; }}

  /* Matrix 2x2 */
  .matrix-2x2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  .matrix-cell {{
    border-radius: 10px;
    padding: 16px;
    text-align: center;
    border: 1px solid var(--border);
  }}
  .matrix-cell .mc-title {{ font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.85; }}
  .matrix-cell .mc-pct {{ font-size: 1.7rem; font-weight: 800; margin: 4px 0 2px; }}
  .matrix-cell .mc-n {{ font-size: 0.8rem; opacity: 0.8; }}

  /* Heatmap Table */
  .hm-table {{ width: 100%; border-collapse: separate; border-spacing: 4px; font-size: 0.78rem; }}
  .hm-table th {{ color: var(--muted); font-weight: 600; padding: 4px; text-align: center; font-size: 0.72rem; }}
  .hm-table td {{
    padding: 10px 6px;
    text-align: center;
    border-radius: 6px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    cursor: default;
  }}
  .hm-table td.row-hdr {{
    background: transparent !important;
    color: var(--muted);
    font-weight: 600;
    text-align: right;
    padding-right: 8px;
    white-space: nowrap;
  }}

  /* Data Table */
  .table-wrap {{ overflow-x: auto; }}
  table.data-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
  }}
  table.data-tbl th {{
    text-align: left;
    padding: 9px 10px;
    border-bottom: 2px solid var(--border);
    color: var(--muted);
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
  }}
  table.data-tbl th:hover {{ color: var(--h1n1); }}
  table.data-tbl td {{
    padding: 8px 10px;
    border-bottom: 1px solid #EEF2F5;
    font-variant-numeric: tabular-nums;
  }}
  table.data-tbl tr:hover td {{ background: #F8FAFC; }}
  .num {{ text-align: right; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
  }}
  .badge-high {{ background: #FEE2E2; color: #991B1B; }}
  .badge-med {{ background: #FEF3C7; color: #92400E; }}
  .badge-low {{ background: #DCFCE7; color: #166534; }}

  /* Tooltip */
  #tooltip {{
    position: fixed;
    display: none;
    pointer-events: none;
    background: #0F172A;
    color: #F8FAFC;
    padding: 8px 11px;
    border-radius: 7px;
    font-size: 0.78rem;
    line-height: 1.4;
    z-index: 999;
    max-width: 260px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.25);
  }}
  .callout {{
    background: #EFF6F8;
    border-left: 4px solid var(--h1n1);
    padding: 10px 14px;
    border-radius: 0 8px 8px 0;
    font-size: 0.83rem;
    color: #1E293B;
    margin-top: 12px;
  }}
  .ml-strip {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 10px;
  }}
  .ml-box {{
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
    font-size: 0.8rem;
  }}
  .ml-box strong {{ color: var(--h1n1); }}
  .ml-box.seas strong {{ color: var(--seas); }}
  .footer-note {{
    text-align: center;
    font-size: 0.76rem;
    color: var(--muted);
    margin-top: 24px;
  }}
</style>
</head>
<body>
<header>
  <div class="header-top">
    <div class="brand">
      <h1>H1N1 &amp; Seasonal Flu Vaccination Analytics</h1>
      <p>National 2009 H1N1 Flu Survey (NHFS) — Interactive Public-Health Decision Dashboard</p>
    </div>
    <div class="sample-pill" id="samplePill">Loading...</div>
  </div>
  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="overview">1. Overview &amp; KPIs</button>
    <button class="tab-btn" data-tab="drivers">2. Drivers &amp; Perceptions</button>
    <button class="tab-btn" data-tab="equity">3. Equity &amp; Targeting</button>
  </nav>
</header>

<div class="container">
  <!-- Persistent Global Filter Bar -->
  <section class="filter-bar" aria-label="Global dashboard filters">
    <div class="filter-group">
      <label for="f_age">Age Group</label>
      <select id="f_age"></select>
    </div>
    <div class="filter-group">
      <label for="f_reg">HHS Geo Region</label>
      <select id="f_reg"></select>
    </div>
    <div class="filter-group">
      <label for="f_inc">Income / Poverty</label>
      <select id="f_inc"></select>
    </div>
    <div class="filter-group">
      <label for="f_ins">Health Insurance</label>
      <select id="f_ins"></select>
    </div>
    <div class="filter-group">
      <label for="f_chr">Chronic Condition</label>
      <select id="f_chr"></select>
    </div>
    <button class="reset-btn" id="resetBtn">Reset Filters</button>
  </section>

  <!-- PAGE 1: OVERVIEW -->
  <main id="page-overview" class="page active">
    <div class="kpi-grid" id="kpiGrid"></div>

    <div class="grid-2-wide">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Dual vs. Single Uptake Matrix</h2>
            <p class="card-subtitle">Share of respondents by H1N1 and Seasonal vaccination status</p>
          </div>
        </div>
        <div class="matrix-2x2" id="dualMatrix"></div>
        <div class="callout" id="warmCallout"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Cross-Vaccine Conversion</h2>
            <p class="card-subtitle">Conditional probability of receiving one vaccine given the other</p>
          </div>
        </div>
        <div class="bar-list" id="convChart"></div>
        <div class="ml-strip" id="mlStrip"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Vaccination Uptake by Age Group</h2>
            <p class="card-subtitle">Seasonal climbs sharply with age; H1N1 stays flat near ~19–24%</p>
          </div>
          <div class="legend">
            <span><i class="dot" style="background:var(--h1n1)"></i>H1N1</span>
            <span><i class="dot" style="background:var(--seas)"></i>Seasonal</span>
          </div>
        </div>
        <div class="bar-list" id="ageChart"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Healthcare Workers vs. General Public</h2>
            <p class="card-subtitle">Uptake comparison across employment in healthcare</p>
          </div>
          <div class="legend">
            <span><i class="dot" style="background:var(--h1n1)"></i>H1N1</span>
            <span><i class="dot" style="background:var(--seas)"></i>Seasonal</span>
            <span><i class="dot" style="background:var(--both)"></i>Both</span>
          </div>
        </div>
        <div class="bar-list" id="hwChart"></div>
      </div>
    </div>
  </main>

  <!-- PAGE 2: DRIVERS & PERCEPTIONS -->
  <main id="page-drivers" class="page">
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Doctor Recommendation Lift</h2>
            <p class="card-subtitle">Uptake by recommendation status (including Missing / Not Reported)</p>
          </div>
        </div>
        <div class="bar-list" id="docReccChart"></div>
        <div class="callout" id="docLiftCallout"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">High-Risk Care Gaps (% Missing Doctor Rec)</h2>
            <p class="card-subtitle">Share with NO recommendation among known-response clinical groups</p>
          </div>
          <div class="legend">
            <span><i class="dot" style="background:var(--h1n1)"></i>No H1N1 Rec</span>
            <span><i class="dot" style="background:var(--seas)"></i>No Seas Rec</span>
          </div>
        </div>
        <div class="bar-list" id="careGapChart"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Perceived Effectiveness × Perceived Illness Risk</h2>
            <p class="card-subtitle">Vaccination rate (%) heatmap — note rating <strong>3 = Don't know</strong></p>
          </div>
          <div class="pill-toggle" id="hmToggle">
            <button class="active" data-hm="h1n1">H1N1</button>
            <button data-hm="seas">Seasonal</button>
          </div>
        </div>
        <div id="hmContainer"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Fear of Getting Sick from Vaccine (1–5)</h2>
            <p class="card-subtitle">Higher worry reduces uptake, though effectiveness &amp; risk dominate</p>
          </div>
          <div class="legend">
            <span><i class="dot" style="background:var(--h1n1)"></i>H1N1</span>
            <span><i class="dot" style="background:var(--seas)"></i>Seasonal</span>
          </div>
        </div>
        <div class="bar-list" id="sickChart"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Preventive Behavior Index (0–7 Behaviors) vs. Vaccination Uptake</h2>
          <p class="card-subtitle">Computed across respondents who answered all 7 behavioral_* survey items</p>
        </div>
        <div class="legend">
          <span><i class="dot" style="background:var(--h1n1)"></i>H1N1 Uptake %</span>
          <span><i class="dot" style="background:var(--seas)"></i>Seasonal Uptake %</span>
        </div>
      </div>
      <div id="behSvgContainer"></div>
    </div>
  </main>

  <!-- PAGE 3: EQUITY & TARGETING -->
  <main id="page-equity" class="page">
    <div class="grid-3">
      <div class="card">
        <div class="card-header"><div><h2 class="card-title">By Education</h2></div></div>
        <div class="bar-list" id="eqEdu"></div>
      </div>
      <div class="card">
        <div class="card-header"><div><h2 class="card-title">By Income / Poverty</h2></div></div>
        <div class="bar-list" id="eqInc"></div>
      </div>
      <div class="card">
        <div class="card-header"><div><h2 class="card-title">By Health Insurance</h2></div></div>
        <div class="bar-list" id="eqIns"></div>
      </div>
    </div>

    <div class="grid-3">
      <div class="card">
        <div class="card-header"><div><h2 class="card-title">By Metro / Rural (MSA)</h2></div></div>
        <div class="bar-list" id="eqMsa"></div>
      </div>
      <div class="card">
        <div class="card-header"><div><h2 class="card-title">By Race / Ethnicity</h2></div></div>
        <div class="bar-list" id="eqRace"></div>
      </div>
      <div class="card">
        <div class="card-header"><div><h2 class="card-title">By HHS Geo Region</h2></div></div>
        <div class="bar-list" id="eqReg"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Priority Outreach Segments (Age Group × Insurance)</h2>
          <p class="card-subtitle">Click column headers to sort by opportunity gap (unvaccinated count) or uptake rate</p>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-tbl" id="segTable">
          <thead>
            <tr>
              <th data-sort="seg">Segment (Age × Insurance)</th>
              <th class="num" data-sort="n">Respondents</th>
              <th class="num" data-sort="hPct">H1N1 %</th>
              <th class="num" data-sort="sPct">Seasonal %</th>
              <th class="num" data-sort="docGap">No H1N1 Rec %</th>
              <th class="num" data-sort="unvacc">Unvaccinated H1N1 (n)</th>
              <th>Priority</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </main>

  <div class="footer-note">
    Source: National 2009 H1N1 Flu Survey (NHFS) · n = 26,707 respondents · Built for offline interactive exploration (zero external CDN dependencies).
  </div>
</div>

<div id="tooltip"></div>

<script>
const DATA = {data_json};
const ML = {ml_json};

const state = {{
  tab: "overview",
  hmTarget: "h1n1",
  sortCol: "unvacc",
  sortDir: -1,
  filters: {{ age: -1, reg: -1, inc: -1, ins: -1, chr: -1 }}
}};

const tooltip = document.getElementById("tooltip");
function showTip(e, html) {{
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  const x = Math.min(window.innerWidth - 280, e.clientX + 14);
  const y = Math.min(window.innerHeight - 100, e.clientY + 14);
  tooltip.style.left = x + "px";
  tooltip.style.top = y + "px";
}}
function hideTip() {{ tooltip.style.display = "none"; }}
function pct(num, den) {{ return den ? (100 * num / den) : 0; }}
function fmtN(x) {{ return x.toLocaleString("en-US"); }}

// Populate global filters
function initFilters() {{
  const map = [
    ["f_age", "age", "All Age Groups"],
    ["f_reg", "reg", "All Regions"],
    ["f_inc", "inc", "All Income Levels"],
    ["f_ins", "ins", "All Insurance Status"],
    ["f_chr", "chr", "All Chronic Status"]
  ];
  map.forEach(([elId, key, allLabel]) => {{
    const sel = document.getElementById(elId);
    sel.innerHTML = `<option value="-1">${{allLabel}}</option>` +
      DATA.labels[key].map((lbl, idx) => `<option value="${{idx}}">${{lbl}}</option>`).join("");
    sel.addEventListener("change", () => {{
      state.filters[key] = parseInt(sel.value, 10);
      renderAll();
    }});
  }});
  document.getElementById("resetBtn").addEventListener("click", () => {{
    map.forEach(([elId, key]) => {{
      state.filters[key] = -1;
      document.getElementById(elId).value = "-1";
    }});
    renderAll();
  }});
}}

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    state.tab = btn.dataset.tab;
    document.getElementById("page-" + state.tab).classList.add("active");
    renderAll();
  }});
}});

// Heatmap toggle
document.querySelectorAll("#hmToggle button").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#hmToggle button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.hmTarget = btn.dataset.hm;
    renderDrivers(getFilteredIndices());
  }});
}});

// Sortable table headers
document.querySelectorAll("#segTable th[data-sort]").forEach(th => {{
  th.addEventListener("click", () => {{
    const col = th.dataset.sort;
    if (state.sortCol === col) state.sortDir *= -1;
    else {{ state.sortCol = col; state.sortDir = col === "seg" ? 1 : -1; }}
    renderEquity(getFilteredIndices());
  }});
}});

function getFilteredIndices() {{
  const C = DATA.cols;
  const f = state.filters;
  const out = [];
  for (let i = 0; i < DATA.n; i++) {{
    if (f.age !== -1 && C.age[i] !== f.age) continue;
    if (f.reg !== -1 && C.reg[i] !== f.reg) continue;
    if (f.inc !== -1 && C.inc[i] !== f.inc) continue;
    if (f.ins !== -1 && C.ins[i] !== f.ins) continue;
    if (f.chr !== -1 && C.chr[i] !== f.chr) continue;
    out.push(i);
  }}
  return out;
}}

function dualBarHTML(label, hPct, sPct, n, maxScale = 100, compact = false) {{
  const hw = Math.min(100, hPct / maxScale * 100);
  const sw = Math.min(100, sPct / maxScale * 100);
  const tip = `${{label}} (n=${{fmtN(n)}})<br>H1N1: <b>${{hPct.toFixed(1)}}%</b> · Seasonal: <b>${{sPct.toFixed(1)}}%</b>`;
  return `
    <div class="bar-row ${{compact ? 'compact' : ''}}" data-tip="${{tip.replace(/"/g, '&quot;')}}">
      <div class="bar-label" title="${{label}}">${{label}}</div>
      <div class="bar-track-dual">
        <div class="bar-track-thin"><div class="bar-fill" style="width:${{hw.toFixed(1)}}%;background:var(--h1n1)"></div></div>
        <div class="bar-track-thin"><div class="bar-fill" style="width:${{sw.toFixed(1)}}%;background:var(--seas)"></div></div>
      </div>
      <div class="bar-val">
        <div style="color:var(--h1n1)">${{hPct.toFixed(1)}}%</div>
        <div style="color:var(--seas)">${{sPct.toFixed(1)}}%</div>
      </div>
    </div>`;
}}

function bindTooltips(container) {{
  container.querySelectorAll("[data-tip]").forEach(el => {{
    el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTip);
  }});
}}

function renderOverview(idxs) {{
  const C = DATA.cols;
  const L = DATA.labels;
  const n = idxs.length;
  let hSum = 0, sSum = 0, both = 0, hOnly = 0, sOnly = 0, neither = 0;
  let rhYes = 0, rhKnown = 0, rsYes = 0, rsKnown = 0;
  const iRhYes = L.rh.indexOf("Yes"), iRhNo = L.rh.indexOf("No");
  const iRsYes = L.rs.indexOf("Yes"), iRsNo = L.rs.indexOf("No");
  let sOnlyNoHRec = 0;

  for (let k = 0; k < n; k++) {{
    const i = idxs[k];
    const h = C.h[i], s = C.s[i];
    hSum += h; sSum += s;
    if (h && s) both++;
    else if (h) hOnly++;
    else if (s) {{ sOnly++; if (C.rh[i] === iRhNo) sOnlyNoHRec++; }}
    else neither++;
    if (C.rh[i] === iRhYes) {{ rhYes++; rhKnown++; }} else if (C.rh[i] === iRhNo) rhKnown++;
    if (C.rs[i] === iRsYes) {{ rsYes++; rsKnown++; }} else if (C.rs[i] === iRsNo) rsKnown++;
  }}

  const hPct = pct(hSum, n), sPct = pct(sSum, n), bPct = pct(both, n);
  const rhPct = pct(rhYes, rhKnown), rsPct = pct(rsYes, rsKnown);

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card neutral"><div class="kpi-label">Respondents</div><div class="kpi-value">${{fmtN(n)}}</div><div class="kpi-sub">${{pct(n, DATA.n).toFixed(1)}}% of total survey</div></div>
    <div class="kpi-card"><div class="kpi-label">H1N1 Uptake</div><div class="kpi-value" style="color:var(--h1n1)">${{hPct.toFixed(1)}}%</div><div class="kpi-sub">${{fmtN(hSum)}} vaccinated</div></div>
    <div class="kpi-card seas"><div class="kpi-label">Seasonal Uptake</div><div class="kpi-value" style="color:var(--seas)">${{sPct.toFixed(1)}}%</div><div class="kpi-sub">${{fmtN(sSum)}} vaccinated</div></div>
    <div class="kpi-card both"><div class="kpi-label">Dual Vaccination</div><div class="kpi-value" style="color:var(--both)">${{bPct.toFixed(1)}}%</div><div class="kpi-sub">${{fmtN(both)}} got both shots</div></div>
    <div class="kpi-card alert"><div class="kpi-label">Doctor Rec (H1N1)</div><div class="kpi-value" style="color:var(--alert)">${{rhPct.toFixed(1)}}%</div><div class="kpi-sub">Seasonal rec: ${{rsPct.toFixed(1)}}% (known)</div></div>
  `;

  // 2x2 Matrix
  document.getElementById("dualMatrix").innerHTML = `
    <div class="matrix-cell" style="background:#F1F5F9;color:#334155">
      <div class="mc-title">Neither Vaccine</div><div class="mc-pct">${{pct(neither,n).toFixed(1)}}%</div><div class="mc-n">${{fmtN(neither)}} respondents</div>
    </div>
    <div class="matrix-cell" style="background:#E0F0F4;color:#0F4C5C">
      <div class="mc-title">H1N1 Only</div><div class="mc-pct">${{pct(hOnly,n).toFixed(1)}}%</div><div class="mc-n">${{fmtN(hOnly)}} respondents</div>
    </div>
    <div class="matrix-cell" style="background:#FEF3C7;color:#92400E">
      <div class="mc-title">Seasonal Only</div><div class="mc-pct">${{pct(sOnly,n).toFixed(1)}}%</div><div class="mc-n">${{fmtN(sOnly)}} respondents</div>
    </div>
    <div class="matrix-cell" style="background:#CCF0EB;color:#0D5B52">
      <div class="mc-title">Both Vaccines</div><div class="mc-pct">${{pct(both,n).toFixed(1)}}%</div><div class="mc-n">${{fmtN(both)}} respondents</div>
    </div>
  `;
  document.getElementById("warmCallout").innerHTML =
    `<strong>Warm Conversion Opportunity:</strong> Of <b>${{fmtN(sOnly)}}</b> "Seasonal Only" respondents in this view, <b>${{fmtN(sOnlyNoHRec)}} (${{pct(sOnlyNoHRec,sOnly).toFixed(1)}}%)</b> reported <b>no doctor recommendation</b> for H1N1.`;

  // Cross-vaccine conversion
  const convRows = [
    ["P(H1N1 | Seasonal)", pct(both, both + sOnly), "#0F4C5C"],
    ["P(H1N1 | No Seasonal)", pct(hOnly, hOnly + neither), "#94A3B8"],
    ["P(Seasonal | H1N1)", pct(both, both + hOnly), "#D97706"],
    ["P(Seasonal | No H1N1)", pct(sOnly, sOnly + neither), "#94A3B8"],
  ];
  const convEl = document.getElementById("convChart");
  convEl.innerHTML = convRows.map(([lbl, v, col]) => `
    <div class="bar-row" data-tip="${{lbl}}: <b>${{v.toFixed(1)}}%</b>">
      <div class="bar-label">${{lbl}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{v.toFixed(1)}}%;background:${{col}}"></div></div>
      <div class="bar-val">${{v.toFixed(1)}}%</div>
    </div>`).join("");
  bindTooltips(convEl);

  document.getElementById("mlStrip").innerHTML = `
    <div class="ml-box"><strong>H1N1 Best Model:</strong> ${{ML.h1n1.model}}<br>ROC-AUC <b>${{ML.h1n1.roc}}</b> · PR-AUC <b>${{ML.h1n1.pr}}</b> · F1 <b>${{ML.h1n1.f1}}</b> (@${{ML.h1n1.thr}})</div>
    <div class="ml-box seas"><strong>Seasonal Best Model:</strong> ${{ML.seas.model}}<br>ROC-AUC <b>${{ML.seas.roc}}</b> · PR-AUC <b>${{ML.seas.pr}}</b> · F1 <b>${{ML.seas.f1}}</b> (@${{ML.seas.thr}})</div>
  `;

  // Age chart
  const ageStats = L.age.map(() => [0,0,0]);
  for (let k = 0; k < n; k++) {{
    const i = idxs[k];
    const g = C.age[i];
    ageStats[g][0]++; ageStats[g][1] += C.h[i]; ageStats[g][2] += C.s[i];
  }}
  const ageEl = document.getElementById("ageChart");
  ageEl.innerHTML = L.age.map((lbl, g) => dualBarHTML(lbl, pct(ageStats[g][1], ageStats[g][0]), pct(ageStats[g][2], ageStats[g][0]), ageStats[g][0], 85)).join("");
  bindTooltips(ageEl);

  // Healthcare worker chart
  const hwStats = L.hw.map(() => [0,0,0,0]);
  for (let k = 0; k < n; k++) {{
    const i = idxs[k];
    const g = C.hw[i];
    hwStats[g][0]++; hwStats[g][1] += C.h[i]; hwStats[g][2] += C.s[i]; hwStats[g][3] += (C.h[i] & C.s[i]);
  }}
  const hwEl = document.getElementById("hwChart");
  hwEl.innerHTML = L.hw.map((lbl, g) => {{
    const [tot, hs, ss, bs] = hwStats[g];
    const hp = pct(hs, tot), sp = pct(ss, tot), bp = pct(bs, tot);
    const tip = `${{lbl}} (n=${{fmtN(tot)}})<br>H1N1: <b>${{hp.toFixed(1)}}%</b> · Seasonal: <b>${{sp.toFixed(1)}}%</b> · Both: <b>${{bp.toFixed(1)}}%</b>`;
    return `
      <div class="bar-row" data-tip="${{tip.replace(/"/g,'&quot;')}}">
        <div class="bar-label">${{lbl}}</div>
        <div class="bar-track-dual">
          <div class="bar-track-thin"><div class="bar-fill" style="width:${{hp.toFixed(1)}}%;background:var(--h1n1)"></div></div>
          <div class="bar-track-thin"><div class="bar-fill" style="width:${{sp.toFixed(1)}}%;background:var(--seas)"></div></div>
          <div class="bar-track-thin"><div class="bar-fill" style="width:${{bp.toFixed(1)}}%;background:var(--both)"></div></div>
        </div>
        <div class="bar-val" style="line-height:1.15">
          <div style="color:var(--h1n1)">${{hp.toFixed(1)}}%</div>
          <div style="color:var(--seas)">${{sp.toFixed(1)}}%</div>
          <div style="color:var(--both)">${{bp.toFixed(1)}}%</div>
        </div>
      </div>`;
  }}).join("");
  bindTooltips(hwEl);
}}

function renderDrivers(idxs) {{
  const C = DATA.cols, L = DATA.labels, n = idxs.length;
  const order = ["Yes", "No", "Missing / Not Reported"];
  const docH = {{}}, docS = {{}};
  order.forEach(o => {{ docH[o] = [0,0]; docS[o] = [0,0]; }});
  for (let k = 0; k < n; k++) {{
    const i = idxs[k];
    const lh = L.rh[C.rh[i]], ls = L.rs[C.rs[i]];
    docH[lh][0]++; docH[lh][1] += C.h[i];
    docS[ls][0]++; docS[ls][1] += C.s[i];
  }}
  const docEl = document.getElementById("docReccChart");
  docEl.innerHTML =
    `<div style="font-size:0.74rem;font-weight:700;color:var(--h1n1);text-transform:uppercase;margin-bottom:2px">H1N1 Vaccine</div>` +
    order.map(o => {{
      const v = pct(docH[o][1], docH[o][0]);
      return `<div class="bar-row" data-tip="H1N1 | Rec=${{o}} (n=${{fmtN(docH[o][0])}}): <b>${{v.toFixed(1)}}%</b>"><div class="bar-label">${{o}}</div><div class="bar-track"><div class="bar-fill" style="width:${{v.toFixed(1)}}%;background:${{o==='Yes'?'var(--h1n1)':o==='No'?'#94A3B8':'#CBD5E1'}}"></div></div><div class="bar-val">${{v.toFixed(1)}}%</div></div>`;
    }}).join("") +
    `<div style="font-size:0.74rem;font-weight:700;color:var(--seas);text-transform:uppercase;margin:8px 0 2px">Seasonal Vaccine</div>` +
    order.map(o => {{
      const v = pct(docS[o][1], docS[o][0]);
      return `<div class="bar-row" data-tip="Seasonal | Rec=${{o}} (n=${{fmtN(docS[o][0])}}): <b>${{v.toFixed(1)}}%</b>"><div class="bar-label">${{o}}</div><div class="bar-track"><div class="bar-fill" style="width:${{v.toFixed(1)}}%;background:${{o==='Yes'?'var(--seas)':o==='No'?'#94A3B8':'#CBD5E1'}}"></div></div><div class="bar-val">${{v.toFixed(1)}}%</div></div>`;
    }}).join("");
  bindTooltips(docEl);

  const hy = pct(docH["Yes"][1], docH["Yes"][0]), hn = pct(docH["No"][1], docH["No"][0]);
  const sy = pct(docS["Yes"][1], docS["Yes"][0]), sn = pct(docS["No"][1], docS["No"][0]);
  document.getElementById("docLiftCallout").innerHTML =
    `<strong>Recommendation Lift:</strong> H1N1 <b>+${{(hy-hn).toFixed(1)}} pp</b> (${{hn>0?(hy/hn).toFixed(2):'—'}}× RR) · Seasonal <b>+${{(sy-sn).toFixed(1)}} pp</b> (${{sn>0?(sy/sn).toFixed(2):'—'}}× RR).`;

  // High-risk care gaps
  const iYes = L.chr.indexOf("Yes"), i65 = L.age.indexOf("65+ Years");
  const iNoH = L.rh.indexOf("No"), iNoS = L.rs.indexOf("No");
  const iMisH = L.rh.indexOf("Missing / Not Reported"), iMisS = L.rs.indexOf("Missing / Not Reported");
  const iUnins = L.ins.indexOf("Uninsured");
  const cgDefs = [
    ["Chronic Condition", i => C.chr[i] === iYes],
    ["Child < 6m Contact", i => C.kid[i] === iYes],
    ["Age 65+ Years", i => C.age[i] === i65],
    ["Uninsured (Known)", i => C.ins[i] === iUnins],
    ["All Filtered", () => true]
  ];
  const cgEl = document.getElementById("careGapChart");
  cgEl.innerHTML = cgDefs.map(([lbl, fn]) => {{
    let kh=0, noh=0, ks=0, nos=0, tot=0;
    for (let k = 0; k < n; k++) {{
      const i = idxs[k];
      if (!fn(i)) continue;
      tot++;
      if (C.rh[i] !== iMisH) {{ kh++; if (C.rh[i] === iNoH) noh++; }}
      if (C.rs[i] !== iMisS) {{ ks++; if (C.rs[i] === iNoS) nos++; }}
    }}
    return dualBarHTML(lbl, pct(noh, kh), pct(nos, ks), tot, 100);
  }}).join("");
  bindTooltips(cgEl);

  // Effectiveness x Risk Heatmap
  const isH = state.hmTarget === "h1n1";
  const effArr = isH ? C.oeh : C.oes;
  const rskArr = isH ? C.orh : C.ors;
  const tgtArr = isH ? C.h : C.s;
  const grid = Array.from({{length: 6}}, () => Array.from({{length: 6}}, () => [0,0]));
  for (let k = 0; k < n; k++) {{
    const i = idxs[k];
    const e = effArr[i], r = rskArr[i];
    if (e >= 1 && e <= 5 && r >= 1 && r <= 5) {{
      grid[e][r][0]++; grid[e][r][1] += tgtArr[i];
    }}
  }}
  const effLabels = ["", "1 Not at all", "2 Not very", "3 Don't know", "4 Somewhat", "5 Very eff."];
  const rskLabels = ["", "1 V.Low", "2 Low", "3 DK", "4 High", "5 V.High"];
  function hmColor(v) {{
    const t = Math.max(0, Math.min(1, v / 85));
    if (isH) {{
      const r = Math.round(240 - t * 225), g = Math.round(249 - t * 173), b = Math.round(252 - t * 160);
      return [`rgb(${{r}},${{g}},${{b}})`, t > 0.48 ? "#fff" : "#0F172A"];
    }} else {{
      const r = Math.round(255 - t * 75), g = Math.round(247 - t * 164), b = Math.round(230 - t * 224);
      return [`rgb(${{r}},${{g}},${{b}})`, t > 0.52 ? "#fff" : "#0F172A"];
    }}
  }}
  let tbl = `<table class="hm-table"><thead><tr><th></th>${{[1,2,3,4,5].map(r=>`<th>${{rskLabels[r]}}</th>`).join("")}}</tr></thead><tbody>`;
  for (let e = 5; e >= 1; e--) {{
    tbl += `<tr><td class="row-hdr">${{effLabels[e]}}</td>`;
    for (let r = 1; r <= 5; r++) {{
      const [cnt, pos] = grid[e][r];
      const v = pct(pos, cnt);
      const [bg, fg] = cnt ? hmColor(v) : ["#F1F5F9", "#94A3B8"];
      const tip = `Eff=${{e}}, Risk=${{r}} (n=${{fmtN(cnt)}})<br>${{isH?'H1N1':'Seasonal'}} Uptake: <b>${{v.toFixed(1)}}%</b>`;
      tbl += `<td style="background:${{bg}};color:${{fg}}" data-tip="${{tip.replace(/"/g,'&quot;')}}">${{cnt ? v.toFixed(0)+'%' : '—'}}</td>`;
    }}
    tbl += `</tr>`;
  }}
  tbl += `</tbody></table><div style="font-size:0.74rem;color:var(--muted);text-align:center;margin-top:6px">Columns: Perceived Illness Risk · Rows: Perceived Vaccine Effectiveness</div>`;
  const hmEl = document.getElementById("hmContainer");
  hmEl.innerHTML = tbl;
  bindTooltips(hmEl);

  // Fear of getting sick from vaccine
  const skLbl = ["", "1 - Not at all worried", "2 - Not very worried", "3 - Don't know", "4 - Somewhat worried", "5 - Very worried"];
  const skH = Array.from({{length:6}}, ()=>[0,0]), skS = Array.from({{length:6}}, ()=>[0,0]);
  for (let k = 0; k < n; k++) {{
    const i = idxs[k];
    if (C.osh[i] >= 1) {{ skH[C.osh[i]][0]++; skH[C.osh[i]][1] += C.h[i]; }}
    if (C.oss[i] >= 1) {{ skS[C.oss[i]][0]++; skS[C.oss[i]][1] += C.s[i]; }}
  }}
  const skEl = document.getElementById("sickChart");
  skEl.innerHTML = [1,2,3,4,5].map(r => dualBarHTML(skLbl[r], pct(skH[r][1], skH[r][0]), pct(skS[r][1], skS[r][0]), skH[r][0], 70)).join("");
  bindTooltips(skEl);

  // Preventive behavior index SVG line chart
  const bStats = Array.from({{length:8}}, ()=>[0,0,0]);
  for (let k = 0; k < n; k++) {{
    const i = idxs[k];
    const b = C.beh[i];
    if (b >= 0 && b <= 7) {{ bStats[b][0]++; bStats[b][1] += C.h[i]; bStats[b][2] += C.s[i]; }}
  }}
  const W = 900, H = 220, padL = 48, padR = 26, padT = 18, padB = 34;
  const xPos = s => padL + (s / 7) * (W - padL - padR);
  const yPos = v => padT + (1 - v / 70) * (H - padT - padB);
  const hPts = [0,1,2,3,4,5,6,7].filter(s=>bStats[s][0]>0).map(s => [s, pct(bStats[s][1], bStats[s][0]), bStats[s][0]]);
  const sPts = [0,1,2,3,4,5,6,7].filter(s=>bStats[s][0]>0).map(s => [s, pct(bStats[s][2], bStats[s][0]), bStats[s][0]]);
  const linePath = pts => pts.map(([s,v], idx) => (idx?'L':'M') + xPos(s).toFixed(1) + ',' + yPos(v).toFixed(1)).join(' ');
  const gridY = [0,20,40,60].map(g => `<line x1="${{padL}}" x2="${{W-padR}}" y1="${{yPos(g)}}" y2="${{yPos(g)}}" stroke="#E2E8F0" /><text x="${{padL-8}}" y="${{yPos(g)+4}}" text-anchor="end" font-size="11" fill="#64748B">${{g}}%</text>`).join('');
  const xTicks = [0,1,2,3,4,5,6,7].map(s => `<text x="${{xPos(s)}}" y="${{H-10}}" text-anchor="middle" font-size="11" fill="#334155">${{s}} (n=${{fmtN(bStats[s][0])}})</text>`).join('');
  const dots = (pts, col, name) => pts.map(([s,v,cnt]) =>
    `<circle cx="${{xPos(s)}}" cy="${{yPos(v)}}" r="5" fill="${{col}}" stroke="#fff" stroke-width="1.5" data-tip="${{name}} | Score=${{s}} (n=${{fmtN(cnt)}}): <b>${{v.toFixed(1)}}%</b>" />` +
    `<text x="${{xPos(s)}}" y="${{yPos(v)-9}}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${{col}}">${{v.toFixed(0)}}%</text>`
  ).join('');
  const svgEl = document.getElementById("behSvgContainer");
  svgEl.innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;max-height:245px">
    ${{gridY}}${{xTicks}}
    <path d="${{linePath(hPts)}}" fill="none" stroke="var(--h1n1)" stroke-width="2.8" />
    <path d="${{linePath(sPts)}}" fill="none" stroke="var(--seas)" stroke-width="2.8" />
    ${{dots(hPts, '#0F4C5C', 'H1N1')}}${{dots(sPts, '#D97706', 'Seasonal')}}
  </svg>`;
  bindTooltips(svgEl);
}}

function renderDimBars(elId, key, idxs, sortByH1N1 = false) {{
  const C = DATA.cols, L = DATA.labels;
  const stats = L[key].map((lbl, g) => ({{ lbl, n:0, h:0, s:0 }}));
  for (let k = 0; k < idxs.length; k++) {{
    const i = idxs[k];
    const g = C[key][i];
    stats[g].n++; stats[g].h += C.h[i]; stats[g].s += C.s[i];
  }}
  let rows = stats.filter(r => r.n > 0).map(r => ({{ ...r, hPct: pct(r.h, r.n), sPct: pct(r.s, r.n) }}));
  if (sortByH1N1) rows.sort((a,b) => a.hPct - b.hPct);
  const el = document.getElementById(elId);
  el.innerHTML = rows.map(r => dualBarHTML(r.lbl, r.hPct, r.sPct, r.n, 85, true)).join("");
  bindTooltips(el);
}}

function renderEquity(idxs) {{
  renderDimBars("eqEdu", "edu", idxs, false);
  renderDimBars("eqInc", "inc", idxs, false);
  renderDimBars("eqIns", "ins", idxs, false);
  renderDimBars("eqMsa", "msa", idxs, false);
  renderDimBars("eqRace", "race", idxs, true);
  renderDimBars("eqReg", "reg", idxs, true);

  // Segment priority table: age_group x health_insurance
  const C = DATA.cols, L = DATA.labels;
  const iNoH = L.rh.indexOf("No"), iMisH = L.rh.indexOf("Missing / Not Reported");
  const buckets = new Map();
  for (let k = 0; k < idxs.length; k++) {{
    const i = idxs[k];
    const key = C.age[i] + "|" + C.ins[i];
    let b = buckets.get(key);
    if (!b) {{
      b = {{ seg: `${{L.age[C.age[i]]}} · ${{L.ins[C.ins[i]]}}`, n:0, h:0, s:0, kh:0, noh:0 }};
      buckets.set(key, b);
    }}
    b.n++; b.h += C.h[i]; b.s += C.s[i];
    if (C.rh[i] !== iMisH) {{ b.kh++; if (C.rh[i] === iNoH) b.noh++; }}
  }}
  const rows = Array.from(buckets.values()).map(b => ({{
    seg: b.seg,
    n: b.n,
    hPct: pct(b.h, b.n),
    sPct: pct(b.s, b.n),
    docGap: pct(b.noh, b.kh),
    unvacc: b.n - b.h
  }}));
  rows.sort((a,b) => {{
    const col = state.sortCol;
    if (col === "seg") return a.seg.localeCompare(b.seg) * state.sortDir;
    return (a[col] - b[col]) * state.sortDir;
  }});

  const tbody = document.querySelector("#segTable tbody");
  tbody.innerHTML = rows.map(r => {{
    let badge = `<span class="badge badge-low">Maintain</span>`;
    if (r.hPct < 15 && r.unvacc >= 800) badge = `<span class="badge badge-high">High Priority</span>`;
    else if (r.hPct < 24 && r.unvacc >= 400) badge = `<span class="badge badge-med">Target</span>`;
    return `<tr>
      <td><b>${{r.seg}}</b></td>
      <td class="num">${{fmtN(r.n)}}</td>
      <td class="num" style="color:var(--h1n1);font-weight:700">${{r.hPct.toFixed(1)}}%</td>
      <td class="num" style="color:var(--seas);font-weight:700">${{r.sPct.toFixed(1)}}%</td>
      <td class="num">${{r.docGap.toFixed(1)}}%</td>
      <td class="num">${{fmtN(r.unvacc)}}</td>
      <td>${{badge}}</td>
    </tr>`;
  }}).join("");
}}

function renderAll() {{
  const idxs = getFilteredIndices();
  document.getElementById("samplePill").textContent =
    `Showing ${{fmtN(idxs.length)}} / ${{fmtN(DATA.n)}} respondents (${{pct(idxs.length, DATA.n).toFixed(1)}}%)`;
  if (state.tab === "overview") renderOverview(idxs);
  else if (state.tab === "drivers") renderDrivers(idxs);
  else renderEquity(idxs);
}}

initFilters();
renderAll();
</script>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")


def export_static_dashboard_pages(df: pd.DataFrame, eda: dict, ml: dict, dash_dir: Path) -> None:
    """Render 3 high-res executive dashboard PNG pages + combined 3-page PDF."""
    p1 = dash_dir / "dashboard_page1_overview.png"
    p2 = dash_dir / "dashboard_page2_drivers.png"
    p3 = dash_dir / "dashboard_page3_equity.png"
    pdf_path = dash_dir / "H1N1_Flu_Vaccines_Dashboard.pdf"

    def header(fig, title: str, subtitle: str, page_no: int):
        fig.text(0.03, 0.955, title, fontsize=18, fontweight="bold", color="#0B3641")
        fig.text(0.03, 0.922, subtitle, fontsize=10.5, color="#475569")
        fig.text(0.97, 0.95, f"Page {page_no} of 3", fontsize=10, fontweight="bold", color="#64748B", ha="right")
        fig.add_artist(plt.Line2D([0.03, 0.97], [0.905, 0.905], color="#CBD5E1", linewidth=1.2))

    # -------- PAGE 1: OVERVIEW --------
    fig1 = plt.figure(figsize=(15.5, 9.2), facecolor="#F8FAFC")
    header(fig1, "H1N1 & Seasonal Flu Vaccines — Executive Overview", "National 2009 H1N1 Flu Survey (NHFS) · n = 26,707 respondents · Zero rows dropped blindly", 1)
    gs1 = gridspec.GridSpec(3, 5, figure=fig1, left=0.04, right=0.96, top=0.88, bottom=0.07, hspace=0.45, wspace=0.35, height_ratios=[0.62, 1.35, 1.15])

    kpis = [
        ("TOTAL RESPONDENTS", f"{len(df):,}", "100% retained via Unknown buckets", "#475569"),
        ("H1N1 UPTAKE", f"{df['h1n1_vaccine'].mean()*100:.2f}%", f"{int(df['h1n1_vaccine'].sum()):,} vaccinated", C_H1N1),
        ("SEASONAL UPTAKE", f"{df['seasonal_vaccine'].mean()*100:.2f}%", f"{int(df['seasonal_vaccine'].sum()):,} vaccinated", C_SEAS),
        ("DUAL UPTAKE (BOTH)", f"{df['both_vaccines'].mean()*100:.2f}%", f"{int(df['both_vaccines'].sum()):,} got both shots", C_BOTH),
        ("DOCTOR REC (H1N1)", f"{df['doctor_recc_h1n1'].dropna().mean()*100:.2f}%", f"Seasonal rec: {df['doctor_recc_seasonal'].dropna().mean()*100:.2f}%", C_ALERT),
    ]
    for i, (lbl, val, sub, col) in enumerate(kpis):
        ax = fig1.add_subplot(gs1[0, i])
        ax.set_facecolor("white")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor("#DCE3E9")
        ax.add_patch(plt.Rectangle((0, 0.88), 1, 0.12, transform=ax.transAxes, color=col, clip_on=False))
        ax.text(0.08, 0.65, lbl, transform=ax.transAxes, fontsize=8, fontweight="bold", color="#64748B")
        ax.text(0.08, 0.30, val, transform=ax.transAxes, fontsize=19, fontweight="bold", color=col)
        ax.text(0.08, 0.08, sub, transform=ax.transAxes, fontsize=8, color="#475569")

    # Dual uptake 2x2
    ax_m = fig1.add_subplot(gs1[1, :2])
    c = eda["q5_dual_uptake"]["counts"]
    tot = len(df)
    mat = np.array([[c["neither"], c["h1n1_only"]], [c["seasonal_only"], c["both"]]]) / tot * 100
    ann = np.array([
        [f"Neither\n{c['neither']:,}\n({mat[0,0]:.1f}%)", f"H1N1 Only\n{c['h1n1_only']:,}\n({mat[0,1]:.1f}%)"],
        [f"Seasonal Only\n{c['seasonal_only']:,}\n({mat[1,0]:.1f}%)", f"Both Vaccines\n{c['both']:,}\n({mat[1,1]:.1f}%)"],
    ])
    sns.heatmap(mat, annot=ann, fmt="", cmap="PuBuGn", cbar=False, linewidths=2.5, linecolor="white", ax=ax_m, annot_kws={"fontsize": 10.5, "fontweight": "bold"})
    ax_m.set_xticklabels(["H1N1 = No", "H1N1 = Yes"]); ax_m.set_yticklabels(["Seasonal = No", "Seasonal = Yes"], rotation=90, va="center")
    ax_m.set_title("Dual vs. Single Uptake Matrix", fontsize=11.5, fontweight="bold", pad=8)

    # Cross-vaccine conversion
    ax_cv = fig1.add_subplot(gs1[1, 2:5])
    q5 = eda["q5_dual_uptake"]
    cv_lbls = ["Got H1N1 |\nGot Seasonal", "Got H1N1 |\nNo Seasonal", "Got Seasonal |\nGot H1N1", "Got Seasonal |\nNo H1N1"]
    cv_vals = [q5["p_h1n1_given_seasonal_pct"], q5["p_h1n1_given_no_seasonal_pct"], q5["p_seasonal_given_h1n1_pct"], q5["p_seasonal_given_no_h1n1_pct"]]
    bars = ax_cv.bar(cv_lbls, cv_vals, color=[C_H1N1, "#94A3B8", C_SEAS, "#94A3B8"], width=0.52)
    for b, v in zip(bars, cv_vals):
        ax_cv.text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10.5)
    ax_cv.set_ylim(0, 98); ax_cv.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax_cv.set_title(f"Cross-Vaccine Conversion (Warm Segment: {eda['strategic_segments']['seasonal_only_no_h1n1_doc_recc']:,} Seasonal-Only adults lacked H1N1 doctor rec)", fontsize=11, fontweight="bold", pad=8)

    # Age group chart
    ax_ag = fig1.add_subplot(gs1[2, :3])
    age_order = ["18 - 34 Years", "35 - 44 Years", "45 - 54 Years", "55 - 64 Years", "65+ Years"]
    ag = df.groupby("age_group")[["h1n1_vaccine", "seasonal_vaccine"]].mean().reindex(age_order) * 100
    x = np.arange(len(age_order))
    b1 = ax_ag.bar(x - 0.19, ag["h1n1_vaccine"], 0.36, color=C_H1N1, label="H1N1")
    b2 = ax_ag.bar(x + 0.19, ag["seasonal_vaccine"], 0.36, color=C_SEAS, label="Seasonal")
    for b in list(b1) + list(b2):
        ax_ag.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8.3, fontweight="bold")
    ax_ag.set_xticks(x); ax_ag.set_xticklabels(age_order); ax_ag.set_ylim(0, 80); ax_ag.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax_ag.set_title("Vaccination Uptake by Age Group", fontsize=11, fontweight="bold", loc="left")
    ax_ag.legend(frameon=True, facecolor="white", loc="upper left")

    # Healthcare worker + ML summary panel
    ax_hw = fig1.add_subplot(gs1[2, 3:])
    hw_s = eda["q3_behaviors_health_workers"]["health_worker_summary"]
    hw_lbls = ["Non-HCW", "Healthcare\nWorker"]
    x2 = np.arange(2)
    bh1 = ax_hw.bar(x2 - 0.18, [hw_s["Non-Healthcare Worker"]["h1n1_pct"], hw_s["Healthcare Worker"]["h1n1_pct"]], 0.34, color=C_H1N1, label="H1N1")
    bs1 = ax_hw.bar(x2 + 0.18, [hw_s["Non-Healthcare Worker"]["seasonal_pct"], hw_s["Healthcare Worker"]["seasonal_pct"]], 0.34, color=C_SEAS, label="Seasonal")
    for b in list(bh1) + list(bs1):
        ax_hw.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax_hw.set_xticks(x2); ax_hw.set_xticklabels(hw_lbls); ax_hw.set_ylim(0, 78); ax_hw.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax_hw.set_title("Healthcare Workers vs. General Public", fontsize=11, fontweight="bold", loc="left")
    ax_hw.legend(frameon=True, facecolor="white", loc="upper left")

    fig1.savefig(p1, dpi=200)

    # -------- PAGE 2: DRIVERS & PERCEPTIONS --------
    fig2 = plt.figure(figsize=(15.5, 9.4), facecolor="#F8FAFC")
    header(fig2, "Drivers, Perceptions & Behavioral Insights", "Doctor recommendations drive ~+39 pp lift; perceived effectiveness × risk shows strong synergy", 2)
    gs2_top = gridspec.GridSpec(1, 3, figure=fig2, left=0.05, right=0.96, top=0.865, bottom=0.51, wspace=0.30)
    gs2_bot = gridspec.GridSpec(1, 2, figure=fig2, left=0.05, right=0.96, top=0.41, bottom=0.11, wspace=0.34, width_ratios=[1.25, 0.95])

    # Doc rec lift
    ax_dr = fig2.add_subplot(gs2_top[0, 0])
    ord_r = ["No", "Yes", "Missing / Not Reported"]
    hr = df.groupby("doctor_recc_h1n1_label")["h1n1_vaccine"].mean().reindex(ord_r) * 100
    sr = df.groupby("doctor_recc_seasonal_label")["seasonal_vaccine"].mean().reindex(ord_r) * 100
    xd = np.arange(3)
    b1 = ax_dr.bar(xd - 0.19, hr, 0.36, color=C_H1N1, label="H1N1")
    b2 = ax_dr.bar(xd + 0.19, sr, 0.36, color=C_SEAS, label="Seasonal")
    for b in list(b1) + list(b2):
        ax_dr.text(b.get_x()+b.get_width()/2, b.get_height()+1.2, f"{b.get_height():.0f}%", ha="center", fontsize=8.3, fontweight="bold")
    ax_dr.set_xticks(xd); ax_dr.set_xticklabels(["No Rec", "Doctor Rec", "Missing"]); ax_dr.set_ylim(0, 88)
    ax_dr.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax_dr.set_title("Doctor Recommendation Lift", fontsize=11.5, fontweight="bold", loc="left")
    ax_dr.legend(frameon=True, facecolor="white", fontsize=8.5)

    # Effectiveness x Risk Heatmaps
    ax_h1 = fig2.add_subplot(gs2_top[0, 1])
    hp = df.dropna(subset=["opinion_h1n1_vacc_effective", "opinion_h1n1_risk"]).pivot_table(index="opinion_h1n1_vacc_effective", columns="opinion_h1n1_risk", values="h1n1_vaccine", aggfunc="mean") * 100
    sns.heatmap(hp.sort_index(ascending=False), annot=True, fmt=".0f", cmap="YlGnBu", vmin=0, vmax=85, ax=ax_h1, cbar=False, linewidths=0.6)
    ax_h1.set_title("H1N1: Effectiveness × Risk (%)", fontsize=11.5, fontweight="bold", loc="left")
    ax_h1.set_xlabel("Risk (3 = Don't know)"); ax_h1.set_ylabel("Effectiveness (3 = DK)")

    ax_h2 = fig2.add_subplot(gs2_top[0, 2])
    sp = df.dropna(subset=["opinion_seas_vacc_effective", "opinion_seas_risk"]).pivot_table(index="opinion_seas_vacc_effective", columns="opinion_seas_risk", values="seasonal_vaccine", aggfunc="mean") * 100
    sns.heatmap(sp.sort_index(ascending=False), annot=True, fmt=".0f", cmap="YlOrBr", vmin=0, vmax=85, ax=ax_h2, cbar=False, linewidths=0.6)
    ax_h2.set_title("Seasonal: Effectiveness × Risk (%)", fontsize=11.5, fontweight="bold", loc="left")
    ax_h2.set_xlabel("Risk (3 = Don't know)"); ax_h2.set_ylabel("")

    # Behavior index trend
    ax_bi = fig2.add_subplot(gs2_bot[0, 0])
    bt = eda["q3_behaviors_health_workers"]["behavior_index_table"]
    sc = [r["score"] for r in bt]
    ax_bi.plot(sc, [r["h1n1_pct"] for r in bt], marker="o", linewidth=2.5, color=C_H1N1, label="H1N1 Uptake %")
    ax_bi.plot(sc, [r["seasonal_pct"] for r in bt], marker="s", linewidth=2.5, color=C_SEAS, label="Seasonal Uptake %")
    for r in bt:
        ax_bi.text(r["score"], r["h1n1_pct"] + 1.8, f"{r['h1n1_pct']:.0f}%", ha="center", fontsize=8.5, color=C_H1N1, fontweight="bold")
        ax_bi.text(r["score"], r["seasonal_pct"] + 1.8, f"{r['seasonal_pct']:.0f}%", ha="center", fontsize=8.5, color=C_SEAS, fontweight="bold")
    ax_bi.set_xticks(sc); ax_bi.set_ylim(0, 72); ax_bi.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax_bi.set_xlabel("Preventive Behavior Index (0 to 7 behaviors)")
    ax_bi.set_title("Preventive Behavior Index vs. Vaccination Rate", fontsize=11.5, fontweight="bold", loc="left")
    ax_bi.legend(frameon=True, facecolor="white", loc="upper left", fontsize=8.5)

    # Care gaps
    ax_cg = fig2.add_subplot(gs2_bot[0, 1])
    cg = eda["q1_doctor_recommendation"]["care_gaps"][:5][::-1]
    yc = np.arange(len(cg))
    ax_cg.barh(yc + 0.17, [r["no_h1n1_recc_pct"] for r in cg], 0.32, color=C_H1N1, label="No H1N1 Rec")
    ax_cg.barh(yc - 0.17, [r["no_seasonal_recc_pct"] for r in cg], 0.32, color=C_SEAS, label="No Seas Rec")
    for yi, r in zip(yc, cg):
        ax_cg.text(r["no_h1n1_recc_pct"]+1, yi+0.17, f"{r['no_h1n1_recc_pct']:.0f}%", va="center", fontsize=7.8)
        ax_cg.text(r["no_seasonal_recc_pct"]+1, yi-0.17, f"{r['no_seasonal_recc_pct']:.0f}%", va="center", fontsize=7.8)
    ax_cg.set_yticks(yc); ax_cg.set_yticklabels([r["group"].replace("Chronic Med Condition", "Chronic Condition").replace("Child < 6 Months Contact", "Child < 6m Contact") for r in cg], fontsize=8.5)
    ax_cg.set_xlim(0, 102); ax_cg.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax_cg.set_title("High-Risk Care Gaps (% No Rec)", fontsize=11.5, fontweight="bold", loc="left")
    ax_cg.legend(frameon=True, facecolor="white", fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    fig2.savefig(p2, dpi=200)

    # -------- PAGE 3: EQUITY & TARGETING --------
    fig3 = plt.figure(figsize=(15.5, 9.2), facecolor="#F8FAFC")
    header(fig3, "Equity, Access & Priority Outreach Segments", "Sharp disparities by insurance coverage, income, education, and geographic region", 3)
    gs3 = gridspec.GridSpec(2, 3, figure=fig3, left=0.11, right=0.96, top=0.87, bottom=0.07, hspace=0.38, wspace=0.42)

    eq_panels = [
        ("education", "Education", ["< 12 Years", "12 Years", "Some College", "College Graduate", "Unknown / Not Reported"]),
        ("income_poverty", "Income / Poverty", ["Below Poverty", "<= $75,000, Above Poverty", "> $75,000", "Unknown / Not Reported"]),
        ("health_insurance_label", "Health Insurance", ["Uninsured", "Unknown / Not Reported", "Insured"]),
        ("census_msa", "Metro / Rural (MSA)", ["Non-MSA", "MSA, Not Principal City", "MSA, Principal City"]),
        ("race", "Race / Ethnicity", None),
        ("hhs_geo_region", "HHS Geo Region (sorted)", None),
    ]
    for idx, (col, ttl, order) in enumerate(eq_panels):
        ax = fig3.add_subplot(gs3[idx // 3, idx % 3])
        tbl = df.groupby(col)[["h1n1_vaccine", "seasonal_vaccine"]].mean() * 100
        if order:
            tbl = tbl.reindex([o for o in order if o in tbl.index])
        else:
            tbl = tbl.sort_values("h1n1_vaccine", ascending=True)
        y = np.arange(len(tbl))
        ax.barh(y + 0.18, tbl["h1n1_vaccine"], 0.34, color=C_H1N1, label="H1N1")
        ax.barh(y - 0.18, tbl["seasonal_vaccine"], 0.34, color=C_SEAS, label="Seasonal")
        ax.axvline(21.25, color=C_H1N1, linestyle=":", linewidth=0.9, alpha=0.7)
        ax.axvline(46.56, color=C_SEAS, linestyle=":", linewidth=0.9, alpha=0.7)
        for yi, vh, vs in zip(y, tbl["h1n1_vaccine"], tbl["seasonal_vaccine"]):
            ax.text(vh + 0.8, yi + 0.18, f"{vh:.1f}%", va="center", fontsize=7.2)
            ax.text(vs + 0.8, yi - 0.18, f"{vs:.1f}%", va="center", fontsize=7.2)
        ax.set_yticks(y); ax.set_yticklabels([str(i) for i in tbl.index], fontsize=8)
        ax.set_xlim(0, 82); ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_title(ttl, fontsize=11.5, fontweight="bold", loc="left")
        if idx == 0:
            ax.legend(frameon=True, facecolor="white", fontsize=8, loc="lower right")

    fig3.savefig(p3, dpi=200)

    # Combined 3-page PDF
    with PdfPages(pdf_path) as pdf:
        for fig in (fig1, fig2, fig3):
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def main() -> None:
    DASH_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV)
    eda = json.loads(EDA_JSON.read_text(encoding="utf-8"))
    ml = json.loads(ML_JSON.read_text(encoding="utf-8"))

    payload = encode_compact_dataset(df)
    html_path = DASH_DIR / "index.html"
    build_html_dashboard(payload, ml, html_path)
    export_static_dashboard_pages(df, eda, ml, DASH_DIR)

    print("=== PHASE 4 DASHBOARD COMPLETE ===")
    print(f"Interactive HTML: {html_path} ({html_path.stat().st_size / 1024:.1f} KB)")
    print(f"Static Exports: dashboard_page1_overview.png, dashboard_page2_drivers.png, dashboard_page3_equity.png, H1N1_Flu_Vaccines_Dashboard.pdf")


if __name__ == "__main__":
    main()
