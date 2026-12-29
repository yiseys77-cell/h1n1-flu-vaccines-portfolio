"""
Phase 2: Exploratory Data Analysis & Public-Health Business Questions
Reads cleaned dataset from data/processed/h1n1_flu_cleaned.csv and raw audit metrics.
Generates statistical test results (JSON) and 6 publication-grade figures.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV = ROOT / "data" / "processed" / "h1n1_flu_cleaned.csv"
DB_PATH = ROOT / "data" / "processed" / "h1n1_flu.db"
FIG_DIR = ROOT / "outputs" / "figures"
METRICS_JSON = ROOT / "outputs" / "metrics" / "phase2_eda.json"

# Cohesive public-health editorial palette
C_H1N1 = "#0F4C5C"       # Deep petrol teal
C_SEAS = "#D97706"       # Warm amber
C_BOTH = "#2A9D8F"       # Sage teal
C_NONE = "#94A3B8"       # Slate gray
C_ALERT = "#C2410C"      # Terracotta alert
C_BG = "#F8FAFC"
C_TEXT = "#0F172A"
C_GRID = "#E2E8F0"

sns.set_theme(style="whitegrid", font_scale=0.95)
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": C_TEXT,
        "text.color": C_TEXT,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "grid.color": C_GRID,
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def cramers_v(table: pd.DataFrame) -> tuple[float, float]:
    chi2, p, _, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = chi2 / n
    # Bias-corrected Cramer's V
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(n - 1, 1))
    rcorr = r - ((r - 1) ** 2) / max(n - 1, 1)
    kcorr = k - ((k - 1) ** 2) / max(n - 1, 1)
    denom = min(kcorr - 1, rcorr - 1)
    v = np.sqrt(phi2corr / denom) if denom > 0 else 0.0
    return float(v), float(p)


def plot_missingness_bias(audit_df: pd.DataFrame, out_path: Path) -> None:
    top = audit_df[audit_df["missing_count"] > 0].head(14).copy()
    top = top.iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.1, 1.0]})

    colors = [
        C_ALERT if p >= 20 else C_SEAS if p >= 5 else C_H1N1
        for p in top["missing_pct"]
    ]
    bars = ax1.barh(top["column_name"], top["missing_pct"], color=colors, height=0.68)
    ax1.set_title("Top 14 Features by Missingness Rate", fontsize=12, fontweight="bold", pad=12, loc="left")
    ax1.set_xlabel("% of Respondents Missing (n = 26,707)")
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_xlim(0, 62)
    for bar, val, cnt in zip(bars, top["missing_pct"], top["missing_count"]):
        ax1.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}% ({cnt:,})", va="center", fontsize=8.5)

    # Dumbbell chart showing H1N1 rate when missing vs observed
    y_pos = np.arange(len(top))
    for i, (_, row) in enumerate(top.iterrows()):
        ax2.plot(
            [row["h1n1_rate_when_missing_pct"], row["h1n1_rate_when_observed_pct"]],
            [i, i],
            color="#94A3B8",
            linewidth=2.0,
            zorder=1,
        )
    ax2.scatter(top["h1n1_rate_when_observed_pct"], y_pos, color=C_H1N1, s=75, label="When Observed", zorder=3)
    ax2.scatter(top["h1n1_rate_when_missing_pct"], y_pos, color=C_ALERT, s=75, label="When Missing", zorder=3)
    ax2.axvline(21.25, color="#64748B", linestyle="--", linewidth=1.1, label="Overall H1N1 (21.25%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(top))
    ax2.set_title("H1N1 Uptake Rate: Observed vs. Missing (MNAR Signal)", fontsize=12, fontweight="bold", pad=12, loc="left")
    ax2.set_xlabel("H1N1 Vaccination Rate (%)")
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_xlim(0, 36)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    fig.suptitle(
        "Phase 1 Audit: Missingness Is High and Informative — Do Not Drop Rows Blindly",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_doctor_recc_and_care_gaps(df: pd.DataFrame, out_path: Path) -> dict:
    order = ["No", "Yes", "Missing / Not Reported"]
    h1n1_grp = df.groupby("doctor_recc_h1n1_label")["h1n1_vaccine"].agg(["count", "mean"]).reindex(order)
    seas_grp = df.groupby("doctor_recc_seasonal_label")["seasonal_vaccine"].agg(["count", "mean"]).reindex(order)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.15]})

    x = np.arange(len(order))
    w = 0.36
    b1 = ax1.bar(x - w / 2, h1n1_grp["mean"] * 100, width=w, color=C_H1N1, label="H1N1 Vaccine")
    b2 = ax1.bar(x + w / 2, seas_grp["mean"] * 100, width=w, color=C_SEAS, label="Seasonal Vaccine")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["No Rec", "Doctor\nRecommended", "Missing /\nNot Reported"])
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("Vaccination Rate (%)")
    ax1.set_title("Vaccination Uptake by Doctor Recommendation", fontsize=12, fontweight="bold", pad=10, loc="left")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Care gap: share of known-response respondents with NO doctor recommendation in key clinical groups
    groups = [
        ("Chronic Med Condition", df[df["chronic_med_condition"] == 1]),
        ("Child < 6 Months Contact", df[df["child_under_6_months"] == 1]),
        ("Age 65+ Years", df[df["age_group"] == "65+ Years"]),
        ("Chronic + Age 65+", df[(df["chronic_med_condition"] == 1) & (df["age_group"] == "65+ Years")]),
        ("Uninsured (Known)", df[df["health_insurance"] == 0]),
        ("Overall Population", df),
    ]
    labels, no_h, no_s = [], [], []
    care_gap_records = []
    for label, sub in groups:
        kh = sub.dropna(subset=["doctor_recc_h1n1"])
        ks = sub.dropna(subset=["doctor_recc_seasonal"])
        pct_no_h = (1 - kh["doctor_recc_h1n1"].mean()) * 100
        pct_no_s = (1 - ks["doctor_recc_seasonal"].mean()) * 100
        labels.append(f"{label}\n(n={len(sub):,})")
        no_h.append(pct_no_h)
        no_s.append(pct_no_s)
        care_gap_records.append(
            {
                "group": label,
                "respondents": int(len(sub)),
                "known_recc_n": int(len(kh)),
                "no_h1n1_recc_count": int((kh["doctor_recc_h1n1"] == 0).sum()),
                "no_h1n1_recc_pct": round(float(pct_no_h), 2),
                "no_seasonal_recc_count": int((ks["doctor_recc_seasonal"] == 0).sum()),
                "no_seasonal_recc_pct": round(float(pct_no_s), 2),
                "h1n1_uptake_pct": round(float(sub["h1n1_vaccine"].mean() * 100), 2),
                "seasonal_uptake_pct": round(float(sub["seasonal_vaccine"].mean() * 100), 2),
            }
        )

    y = np.arange(len(labels))[::-1]
    ax2.barh(y + 0.18, no_h, height=0.34, color=C_H1N1, label="No H1N1 Rec (%)")
    ax2.barh(y - 0.18, no_s, height=0.34, color=C_SEAS, label="No Seasonal Rec (%)")
    for yi, vh, vs in zip(y, no_h, no_s):
        ax2.text(vh + 0.8, yi + 0.18, f"{vh:.1f}%", va="center", fontsize=8)
        ax2.text(vs + 0.8, yi - 0.18, f"{vs:.1f}%", va="center", fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_xlim(0, 102)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_xlabel("% Without Doctor Recommendation (among known responses)")
    ax2.set_title("Clinical Care Gaps: High-Risk Groups Missing Recommendations", fontsize=12, fontweight="bold", pad=10, loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.suptitle(
        "Q1: Doctor Recommendation Is the Strongest Modifiable Lever — Yet Most High-Risk Adults Lack One",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    h_yes, h_no = h1n1_grp.loc["Yes", "mean"] * 100, h1n1_grp.loc["No", "mean"] * 100
    s_yes, s_no = seas_grp.loc["Yes", "mean"] * 100, seas_grp.loc["No", "mean"] * 100
    return {
        "h1n1_by_recc": {k: {"n": int(v["count"]), "uptake_pct": round(float(v["mean"] * 100), 2)} for k, v in h1n1_grp.iterrows()},
        "seasonal_by_recc": {k: {"n": int(v["count"]), "uptake_pct": round(float(v["mean"] * 100), 2)} for k, v in seas_grp.iterrows()},
        "h1n1_lift_pp": round(float(h_yes - h_no), 2),
        "h1n1_relative_risk": round(float(h_yes / h_no), 2),
        "seasonal_lift_pp": round(float(s_yes - s_no), 2),
        "seasonal_relative_risk": round(float(s_yes / s_no), 2),
        "care_gaps": care_gap_records,
    }


def plot_perceptions(df: pd.DataFrame, out_path: Path) -> dict:
    short_eff = {1: "1\nNot at all", 2: "2\nNot very", 3: "3\nDon't know", 4: "4\nSomewhat", 5: "5\nVery eff."}
    short_rsk = {1: "1\nVery low", 2: "2\nSomewhat low", 3: "3\nDon't know", 4: "4\nSomewhat high", 5: "5\nVery high"}
    short_sck = {1: "1\nNot worried", 2: "2\nNot very", 3: "3\nDon't know", 4: "4\nSomewhat", 5: "5\nVery worried"}

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), gridspec_kw={"height_ratios": [1.0, 1.15]})

    dims = [
        ("Perceived Effectiveness", "opinion_h1n1_vacc_effective", "opinion_seas_vacc_effective", short_eff),
        ("Perceived Illness Risk", "opinion_h1n1_risk", "opinion_seas_risk", short_rsk),
        ("Fear of Side Effects", "opinion_h1n1_sick_from_vacc", "opinion_seas_sick_from_vacc", short_sck),
    ]
    perception_summary = {}
    for col_i, (title, hcol, scol, labels_map) in enumerate(dims):
        ax = axes[0, col_i]
        hs = df.dropna(subset=[hcol]).groupby(hcol)["h1n1_vaccine"].mean() * 100
        ss = df.dropna(subset=[scol]).groupby(scol)["seasonal_vaccine"].mean() * 100
        xs = [1, 2, 3, 4, 5]
        ax.bar([x - 0.19 for x in xs], [hs.get(x, 0) for x in xs], width=0.36, color=C_H1N1, label="H1N1")
        ax.bar([x + 0.19 for x in xs], [ss.get(x, 0) for x in xs], width=0.36, color=C_SEAS, label="Seasonal")
        # Highlight rating 3 = Don't know!
        ax.axvspan(2.55, 3.45, color="#FEF3C7", alpha=0.45, zorder=0)
        ax.text(3.0, ax.get_ylim()[1] * 0.96, "DK", ha="center", va="top", fontsize=7.5, color="#92400E", fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([labels_map[x] for x in xs], fontsize=7.8)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_ylim(0, 82)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        if col_i == 0:
            ax.set_ylabel("Vaccination Rate (%)")
            ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)
        perception_summary[title] = {
            "h1n1_pct_by_rating": {str(k): round(float(hs.get(k, 0)), 2) for k in xs},
            "seasonal_pct_by_rating": {str(k): round(float(ss.get(k, 0)), 2) for k in xs},
        }

    # Bottom row: Heatmaps of Effectiveness x Risk for H1N1 and Seasonal, plus H1N1 gap diff
    h_piv = df.dropna(subset=["opinion_h1n1_vacc_effective", "opinion_h1n1_risk"]).pivot_table(
        index="opinion_h1n1_vacc_effective", columns="opinion_h1n1_risk", values="h1n1_vaccine", aggfunc="mean"
    ) * 100
    s_piv = df.dropna(subset=["opinion_seas_vacc_effective", "opinion_seas_risk"]).pivot_table(
        index="opinion_seas_vacc_effective", columns="opinion_seas_risk", values="seasonal_vaccine", aggfunc="mean"
    ) * 100
    h_cnt = df.dropna(subset=["opinion_h1n1_vacc_effective", "opinion_h1n1_risk"]).pivot_table(
        index="opinion_h1n1_vacc_effective", columns="opinion_h1n1_risk", values="respondent_id", aggfunc="count"
    )

    sns.heatmap(
        h_piv.sort_index(ascending=False), annot=True, fmt=".1f", cmap="YlGnBu", vmin=0, vmax=85,
        ax=axes[1, 0], cbar_kws={"label": "H1N1 Uptake (%)"}, linewidths=0.5, linecolor="white"
    )
    axes[1, 0].set_title("H1N1: Effectiveness × Risk Uptake (%)", fontsize=11, fontweight="bold", pad=8)
    axes[1, 0].set_xlabel("Perceived H1N1 Risk (3 = Don't know)")
    axes[1, 0].set_ylabel("Perceived Effectiveness (3 = Don't know)")

    sns.heatmap(
        s_piv.sort_index(ascending=False), annot=True, fmt=".1f", cmap="YlOrBr", vmin=0, vmax=85,
        ax=axes[1, 1], cbar_kws={"label": "Seasonal Uptake (%)"}, linewidths=0.5, linecolor="white"
    )
    axes[1, 1].set_title("Seasonal: Effectiveness × Risk Uptake (%)", fontsize=11, fontweight="bold", pad=8)
    axes[1, 1].set_xlabel("Perceived Seasonal Risk (3 = Don't know)")
    axes[1, 1].set_ylabel("")

    # Show where people actually sit (respondent count % for H1N1 Effectiveness x Risk)
    sns.heatmap(
        (h_cnt / h_cnt.to_numpy().sum() * 100).sort_index(ascending=False),
        annot=True, fmt=".1f", cmap="Greys", vmin=0, vmax=15,
        ax=axes[1, 2], cbar_kws={"label": "% of Respondents"}, linewidths=0.5, linecolor="white"
    )
    axes[1, 2].set_title("H1N1 Population Share (%): Where Adults Sit", fontsize=11, fontweight="bold", pad=8)
    axes[1, 2].set_xlabel("Perceived H1N1 Risk (3 = Don't know)")
    axes[1, 2].set_ylabel("")

    fig.suptitle(
        "Q2: Beliefs vs. Behavior — Note Non-Monotonic '3 = Don't Know' Coding & Effectiveness×Risk Synergy",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return perception_summary


def plot_behaviors_and_health_workers(df: pd.DataFrame, out_path: Path) -> dict:
    beh_cols = [
        ("behavioral_wash_hands", "Wash Hands"),
        ("behavioral_touch_face", "Avoid Touch Face"),
        ("behavioral_avoidance", "Avoid Sick People"),
        ("behavioral_large_gatherings", "Skip Large Gatherings"),
        ("behavioral_outside_home", "Limit Outside Contact"),
        ("behavioral_face_mask", "Bought Face Mask"),
        ("behavioral_antiviral_meds", "Antiviral Meds"),
    ]
    complete_beh = df[df["behavioral_answered_cnt"] == 7].copy()
    idx_grp = complete_beh.groupby("behavioral_index_raw")[["h1n1_vaccine", "seasonal_vaccine"]].agg(["count", "mean"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})

    scores = idx_grp.index.tolist()
    ax1.plot(scores, idx_grp[("h1n1_vaccine", "mean")] * 100, marker="o", linewidth=2.4, color=C_H1N1, label="H1N1")
    ax1.plot(scores, idx_grp[("seasonal_vaccine", "mean")] * 100, marker="s", linewidth=2.4, color=C_SEAS, label="Seasonal")
    for s in scores:
        hv = idx_grp.loc[s, ("h1n1_vaccine", "mean")] * 100
        sv = idx_grp.loc[s, ("seasonal_vaccine", "mean")] * 100
        ax1.text(s, hv + 1.8, f"{hv:.0f}%", ha="center", fontsize=7.5, color=C_H1N1)
        ax1.text(s, sv + 1.8, f"{sv:.0f}%", ha="center", fontsize=7.5, color=C_SEAS)
    ax1.set_xticks(scores)
    ax1.set_xlabel("Preventive Behavior Index (0 to 7 behaviors)")
    ax1.set_ylabel("Vaccination Rate (%)")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_ylim(0, 72)
    ax1.set_title("Behavior Count vs. Vaccine Uptake", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Individual behavior lift (percentage points: Yes minus No) for H1N1 & Seasonal
    lifts_h, lifts_s, bnames = [], [], []
    beh_stats = []
    for col, name in beh_cols:
        sub = df.dropna(subset=[col])
        h1 = sub.loc[sub[col] == 1, "h1n1_vaccine"].mean() * 100
        h0 = sub.loc[sub[col] == 0, "h1n1_vaccine"].mean() * 100
        s1 = sub.loc[sub[col] == 1, "seasonal_vaccine"].mean() * 100
        s0 = sub.loc[sub[col] == 0, "seasonal_vaccine"].mean() * 100
        bnames.append(name)
        lifts_h.append(h1 - h0)
        lifts_s.append(s1 - s0)
        beh_stats.append(
            {
                "behavior": col,
                "label": name,
                "prevalence_pct": round(float(sub[col].mean() * 100), 2),
                "h1n1_yes_pct": round(float(h1), 2),
                "h1n1_no_pct": round(float(h0), 2),
                "h1n1_lift_pp": round(float(h1 - h0), 2),
                "seasonal_yes_pct": round(float(s1), 2),
                "seasonal_no_pct": round(float(s0), 2),
                "seasonal_lift_pp": round(float(s1 - s0), 2),
            }
        )

    y = np.arange(len(bnames))[::-1]
    ax2.barh(y + 0.18, lifts_h, height=0.34, color=C_H1N1, label="H1N1 Lift (pp)")
    ax2.barh(y - 0.18, lifts_s, height=0.34, color=C_SEAS, label="Seasonal Lift (pp)")
    ax2.axvline(0, color="#334155", linewidth=0.9)
    for yi, vh, vs in zip(y, lifts_h, lifts_s):
        ax2.text(vh + (0.3 if vh >= 0 else -0.3), yi + 0.18, f"{vh:+.1f}", va="center", ha="left" if vh >= 0 else "right", fontsize=7.5)
        ax2.text(vs + (0.3 if vs >= 0 else -0.3), yi - 0.18, f"{vs:+.1f}", va="center", ha="left" if vs >= 0 else "right", fontsize=7.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(bnames, fontsize=8.8)
    ax2.set_xlabel("Percentage-Point Difference (Practicing vs. Not)")
    ax2.set_xlim(-2, 18)
    ax2.set_title("Individual Behavior Uplift (pp)", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    # Healthcare workers vs General population
    hw_order = ["Non-Healthcare Worker", "Healthcare Worker", "Unknown / Not Reported"]
    hw_tbl = df.groupby("health_worker_label")[["h1n1_vaccine", "seasonal_vaccine", "both_vaccines"]].mean().reindex(hw_order) * 100
    hw_cnt = df.groupby("health_worker_label")["respondent_id"].count().reindex(hw_order)
    x = np.arange(len(hw_order))
    b1 = ax3.bar(x - 0.25, hw_tbl["h1n1_vaccine"], width=0.24, color=C_H1N1, label="H1N1")
    b2 = ax3.bar(x, hw_tbl["seasonal_vaccine"], width=0.24, color=C_SEAS, label="Seasonal")
    b3 = ax3.bar(x + 0.25, hw_tbl["both_vaccines"], width=0.24, color=C_BOTH, label="Both")
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"Non-HCW\n(n={hw_cnt.iloc[0]:,})", f"Health Worker\n(n={hw_cnt.iloc[1]:,})", f"Unknown\n(n={hw_cnt.iloc[2]:,})"], fontsize=8.5)
    ax3.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax3.set_ylim(0, 75)
    ax3.set_title("Healthcare Workers vs. Public", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax3.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2)

    fig.suptitle(
        "Q3: Preventive Behaviors Correlate Modestly — Healthcare Workers Lead Uptake by ~20–22 pp",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    # Check Spearman correlation of behavior index with targets
    rho_h, p_h = stats.spearmanr(complete_beh["behavioral_index_raw"], complete_beh["h1n1_vaccine"])
    rho_s, p_s = stats.spearmanr(complete_beh["behavioral_index_raw"], complete_beh["seasonal_vaccine"])

    return {
        "complete_behavior_n": int(len(complete_beh)),
        "behavior_index_table": [
            {
                "score": int(s),
                "n": int(idx_grp.loc[s, ("h1n1_vaccine", "count")]),
                "h1n1_pct": round(float(idx_grp.loc[s, ("h1n1_vaccine", "mean")] * 100), 2),
                "seasonal_pct": round(float(idx_grp.loc[s, ("seasonal_vaccine", "mean")] * 100), 2),
            }
            for s in scores
        ],
        "spearman_h1n1": {"rho": round(float(rho_h), 4), "p_value": float(p_h)},
        "spearman_seasonal": {"rho": round(float(rho_s), 4), "p_value": float(p_s)},
        "individual_behaviors": beh_stats,
        "health_worker_summary": {
            k: {
                "n": int(hw_cnt[k]),
                "h1n1_pct": round(float(hw_tbl.loc[k, "h1n1_vaccine"]), 2),
                "seasonal_pct": round(float(hw_tbl.loc[k, "seasonal_vaccine"]), 2),
                "both_pct": round(float(hw_tbl.loc[k, "both_vaccines"]), 2),
            }
            for k in hw_order
        },
    }


def plot_equity_demographics(df: pd.DataFrame, out_path: Path) -> dict:
    panels = [
        ("age_group", "Age Group", ["18 - 34 Years", "35 - 44 Years", "45 - 54 Years", "55 - 64 Years", "65+ Years"]),
        ("education", "Education", ["< 12 Years", "12 Years", "Some College", "College Graduate", "Unknown / Not Reported"]),
        ("income_poverty", "Income / Poverty", ["Below Poverty", "<= $75,000, Above Poverty", "> $75,000", "Unknown / Not Reported"]),
        ("health_insurance_label", "Health Insurance", ["Uninsured", "Unknown / Not Reported", "Insured"]),
        ("census_msa", "Metro / Rural (MSA)", ["Non-MSA", "MSA, Not Principal City", "MSA, Principal City"]),
        ("hhs_geo_region", "HHS Geo Region (sorted by H1N1)", None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6))
    axes = axes.ravel()
    equity_out = {}

    for ax, (col, title, order) in zip(axes, panels):
        tbl = df.groupby(col)[["h1n1_vaccine", "seasonal_vaccine"]].agg(["count", "mean"])
        if order is not None:
            tbl = tbl.reindex([o for o in order if o in tbl.index])
        else:
            tbl = tbl.sort_values(("h1n1_vaccine", "mean"), ascending=True)

        y = np.arange(len(tbl))
        hv = tbl[("h1n1_vaccine", "mean")] * 100
        sv = tbl[("seasonal_vaccine", "mean")] * 100
        ax.barh(y + 0.18, hv, height=0.34, color=C_H1N1, label="H1N1")
        ax.barh(y - 0.18, sv, height=0.34, color=C_SEAS, label="Seasonal")
        ax.axvline(21.25, color=C_H1N1, linestyle=":", linewidth=0.9, alpha=0.6)
        ax.axvline(46.56, color=C_SEAS, linestyle=":", linewidth=0.9, alpha=0.6)

        for yi, v_h, v_s in zip(y, hv, sv):
            ax.text(v_h + 0.8, yi + 0.18, f"{v_h:.1f}%", va="center", fontsize=7.2)
            ax.text(v_s + 0.8, yi - 0.18, f"{v_s:.1f}%", va="center", fontsize=7.2)

        ax.set_yticks(y)
        ax.set_yticklabels([str(i) for i in tbl.index], fontsize=8.3)
        ax.set_xlim(0, 82)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8, loc="left")
        if col == "age_group":
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

        equity_out[col] = [
            {
                "category": str(idx),
                "n": int(tbl.loc[idx, ("h1n1_vaccine", "count")]),
                "h1n1_pct": round(float(tbl.loc[idx, ("h1n1_vaccine", "mean")] * 100), 2),
                "seasonal_pct": round(float(tbl.loc[idx, ("seasonal_vaccine", "mean")] * 100), 2),
            }
            for idx in tbl.index
        ]

    # Also store race & sex stats
    for extra in ["race", "sex"]:
        t = df.groupby(extra)[["h1n1_vaccine", "seasonal_vaccine"]].agg(["count", "mean"])
        equity_out[extra] = [
            {
                "category": str(idx),
                "n": int(t.loc[idx, ("h1n1_vaccine", "count")]),
                "h1n1_pct": round(float(t.loc[idx, ("h1n1_vaccine", "mean")] * 100), 2),
                "seasonal_pct": round(float(t.loc[idx, ("seasonal_vaccine", "mean")] * 100), 2),
            }
            for idx in t.index
        ]

    fig.suptitle(
        "Q4: Demographics, Access & Inequality — Sharp Gaps by Insurance, Income, Education & Age",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return equity_out


def plot_dual_uptake(df: pd.DataFrame, out_path: Path) -> dict:
    ct = pd.crosstab(df["seasonal_vaccine"], df["h1n1_vaccine"])
    n_neither = int(ct.loc[0, 0])
    n_seas_only = int(ct.loc[1, 0])
    n_h1n1_only = int(ct.loc[0, 1])
    n_both = int(ct.loc[1, 1])
    total = len(df)

    p_h_given_s = n_both / (n_both + n_seas_only) * 100
    p_h_given_not_s = n_h1n1_only / (n_h1n1_only + n_neither) * 100
    p_s_given_h = n_both / (n_both + n_h1n1_only) * 100
    p_s_given_not_h = n_seas_only / (n_seas_only + n_neither) * 100
    chi2, p_val, _, _ = stats.chi2_contingency(ct)
    phi = np.sqrt(chi2 / total)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.05, 1.0]})

    mat_pct = ct / total * 100
    annot = np.array(
        [
            [f"Neither\n{n_neither:,}\n({n_neither/total*100:.1f}%)", f"H1N1 Only\n{n_h1n1_only:,}\n({n_h1n1_only/total*100:.1f}%)"],
            [f"Seasonal Only\n{n_seas_only:,}\n({n_seas_only/total*100:.1f}%)", f"Both Vaccines\n{n_both:,}\n({n_both/total*100:.1f}%)"],
        ]
    )
    sns.heatmap(
        mat_pct, annot=annot, fmt="", cmap="PuBuGn", cbar=False, linewidths=2.5, linecolor="white",
        ax=ax1, annot_kws={"fontsize": 11, "fontweight": "bold"}
    )
    ax1.set_xticklabels(["H1N1 = No (0)", "H1N1 = Yes (1)"], fontsize=10.5)
    ax1.set_yticklabels(["Seasonal = No (0)", "Seasonal = Yes (1)"], fontsize=10.5, rotation=90, va="center")
    ax1.set_xlabel("")
    ax1.set_ylabel("")
    ax1.set_title("2×2 Dual vs. Single Uptake Matrix (n = 26,707)", fontsize=12, fontweight="bold", pad=12)

    labels = [
        "Got H1N1 |\nGot Seasonal",
        "Got H1N1 |\nNo Seasonal",
        "Got Seasonal |\nGot H1N1",
        "Got Seasonal |\nNo H1N1",
    ]
    vals = [p_h_given_s, p_h_given_not_s, p_s_given_h, p_s_given_not_h]
    cols = [C_H1N1, "#94A3B8", C_SEAS, "#94A3B8"]
    bars = ax2.bar(labels, vals, color=cols, width=0.58)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Conditional Probability (%)")
    ax2.set_title(f"Cross-Vaccine Conversion (φ = {phi:.3f}, p < 0.001)", fontsize=12, fontweight="bold", pad=12)

    fig.suptitle(
        "Q5: 82.8% of H1N1 Recipients Also Got Seasonal — Yet 62.2% of Seasonal Recipients Skipped H1N1",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "counts": {
            "neither": n_neither,
            "seasonal_only": n_seas_only,
            "h1n1_only": n_h1n1_only,
            "both": n_both,
        },
        "pct": {
            "neither": round(n_neither / total * 100, 2),
            "seasonal_only": round(n_seas_only / total * 100, 2),
            "h1n1_only": round(n_h1n1_only / total * 100, 2),
            "both": round(n_both / total * 100, 2),
        },
        "p_h1n1_given_seasonal_pct": round(p_h_given_s, 2),
        "p_h1n1_given_no_seasonal_pct": round(p_h_given_not_s, 2),
        "p_seasonal_given_h1n1_pct": round(p_s_given_h, 2),
        "p_seasonal_given_no_h1n1_pct": round(p_s_given_not_h, 2),
        "phi_coefficient": round(float(phi), 4),
        "chi2": round(float(chi2), 2),
    }


def compute_cramers_ranking(df: pd.DataFrame) -> dict:
    """Rank categorical/ordinal/binary features by bias-corrected Cramer's V against each target."""
    features = [
        "doctor_recc_h1n1_label",
        "doctor_recc_seasonal_label",
        "opinion_h1n1_vacc_effective_label",
        "opinion_h1n1_risk_label",
        "opinion_h1n1_sick_from_vacc_label",
        "opinion_seas_vacc_effective_label",
        "opinion_seas_risk_label",
        "opinion_seas_sick_from_vacc_label",
        "h1n1_concern_label",
        "h1n1_knowledge_label",
        "health_worker_label",
        "health_insurance_label",
        "chronic_med_condition_label",
        "child_under_6_months_label",
        "age_group",
        "education",
        "income_poverty",
        "race",
        "sex",
        "census_msa",
        "hhs_geo_region",
        "employment_status",
        "marital_status",
        "rent_or_own",
    ]
    out = {}
    for target in ["h1n1_vaccine", "seasonal_vaccine"]:
        rows = []
        for f in features:
            v, p = cramers_v(pd.crosstab(df[f], df[target]))
            rows.append({"feature": f, "cramers_v": round(v, 4), "p_value": float(p)})
        rows.sort(key=lambda r: r["cramers_v"], reverse=True)
        out[target] = rows[:12]
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_CSV)
    conn = sqlite3.connect(DB_PATH)
    audit_df = pd.read_sql_query("SELECT * FROM stg_missingness_audit ORDER BY missing_pct DESC", conn)
    conn.close()

    plot_missingness_bias(audit_df, FIG_DIR / "eda_01_missingness_bias.png")
    q1 = plot_doctor_recc_and_care_gaps(df, FIG_DIR / "eda_02_doctor_recc_and_care_gaps.png")
    q2 = plot_perceptions(df, FIG_DIR / "eda_03_perception_gap_heatmaps.png")
    q3 = plot_behaviors_and_health_workers(df, FIG_DIR / "eda_04_behaviors_and_health_workers.png")
    q4 = plot_equity_demographics(df, FIG_DIR / "eda_05_equity_and_demographics.png")
    q5 = plot_dual_uptake(df, FIG_DIR / "eda_06_dual_uptake_matrix.png")
    cv_rank = compute_cramers_ranking(df)

    # Identify top warm-conversion segment size ("Seasonal Only" with doctor_recc_h1n1 = 0)
    seas_only = df[(df["seasonal_vaccine"] == 1) & (df["h1n1_vaccine"] == 0)]
    seas_only_no_h_recc = int((seas_only["doctor_recc_h1n1"] == 0).sum())

    # High-risk (chronic OR child < 6m) counts
    hr = df[df["high_risk_flag"] == 1]
    hr_known = hr.dropna(subset=["doctor_recc_h1n1"])

    results = {
        "q1_doctor_recommendation": q1,
        "q2_perceptions": q2,
        "q3_behaviors_health_workers": q3,
        "q4_equity_demographics": q4,
        "q5_dual_uptake": q5,
        "cramers_v_top12": cv_rank,
        "strategic_segments": {
            "seasonal_only_total": int(len(seas_only)),
            "seasonal_only_no_h1n1_doc_recc": seas_only_no_h_recc,
            "seasonal_only_no_h1n1_doc_recc_pct": round(100.0 * seas_only_no_h_recc / len(seas_only), 2),
            "high_risk_total": int(len(hr)),
            "high_risk_known_doc_recc_n": int(len(hr_known)),
            "high_risk_no_h1n1_doc_recc_n": int((hr_known["doctor_recc_h1n1"] == 0).sum()),
            "high_risk_no_h1n1_doc_recc_pct": round(100.0 * (hr_known["doctor_recc_h1n1"] == 0).mean(), 2),
        },
    }
    METRICS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== PHASE 2 EDA COMPLETE ===")
    print(f"Q1 H1N1 lift from Doctor Rec: +{q1['h1n1_lift_pp']} pp ({q1['h1n1_relative_risk']}x RR)")
    print(f"Q1 Seasonal lift from Doctor Rec: +{q1['seasonal_lift_pp']} pp ({q1['seasonal_relative_risk']}x RR)")
    print(f"Q3 Health worker H1N1: {q3['health_worker_summary']['Healthcare Worker']['h1n1_pct']}% vs Non-HCW: {q3['health_worker_summary']['Non-Healthcare Worker']['h1n1_pct']}%")
    print(f"Q3 Health worker Seasonal: {q3['health_worker_summary']['Healthcare Worker']['seasonal_pct']}% vs Non-HCW: {q3['health_worker_summary']['Non-Healthcare Worker']['seasonal_pct']}%")
    print(f"Q3 Spearman behavior index: H1N1 rho={q3['spearman_h1n1']['rho']}, Seasonal rho={q3['spearman_seasonal']['rho']}")
    print(f"Q5 P(H1N1 | Seasonal) = {q5['p_h1n1_given_seasonal_pct']}% | P(Seasonal | H1N1) = {q5['p_seasonal_given_h1n1_pct']}% | phi = {q5['phi_coefficient']}")
    print(f"Strategic Warm Segment (Seasonal Only, No H1N1 Doc Rec): {seas_only_no_h_recc:,} / {len(seas_only):,} ({results['strategic_segments']['seasonal_only_no_h1n1_doc_recc_pct']}%)")
    print("Top 5 Cramer's V for H1N1:", [(r["feature"], r["cramers_v"]) for r in cv_rank["h1n1_vaccine"][:5]])
    print("Top 5 Cramer's V for Seasonal:", [(r["feature"], r["cramers_v"]) for r in cv_rank["seasonal_vaccine"][:5]])
    print(f"Saved 6 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
