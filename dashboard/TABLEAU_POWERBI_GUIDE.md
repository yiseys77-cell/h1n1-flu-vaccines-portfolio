# Tableau & Power BI Dashboard Build Guide

All cleaned datasets and pre-aggregated SQL views are exported under `data/processed/` so you can recreate the 3-page executive dashboard directly in **Tableau Desktop / Public** or **Power BI Desktop** in under 15 minutes.

## 1. Recommended Data Source

- **Primary flat table (enables full cross-filtering across all slicers):**
  `data/processed/h1n1_flu_cleaned.csv` (26,707 rows × 62 columns, PK = `respondent_id`)
- **Pre-aggregated view CSVs (fast validation checks / summary cards):**
  `data/processed/bi_exports/vw_*.csv`
- **Model prediction scores (for targeting scorecards):**
  `data/processed/bi_exports/model_predictions_test.csv`

## 2. Core Measures / Calculated Fields

### Power BI (DAX)
```dax
Total Respondents = COUNTROWS(fact_flu_survey_clean)

H1N1 Uptake % = DIVIDE(SUM(fact_flu_survey_clean[h1n1_vaccine]), [Total Respondents])

Seasonal Uptake % = DIVIDE(SUM(fact_flu_survey_clean[seasonal_vaccine]), [Total Respondents])

Dual Uptake % = DIVIDE(SUM(fact_flu_survey_clean[both_vaccines]), [Total Respondents])

Doctor Rec H1N1 % =
DIVIDE(
    CALCULATE(COUNTROWS(fact_flu_survey_clean), fact_flu_survey_clean[doctor_recc_h1n1] = 1),
    CALCULATE(COUNTROWS(fact_flu_survey_clean), NOT ISBLANK(fact_flu_survey_clean[doctor_recc_h1n1]))
)

P(H1N1 | Seasonal) =
DIVIDE(
    CALCULATE(COUNTROWS(fact_flu_survey_clean), fact_flu_survey_clean[both_vaccines] = 1),
    CALCULATE(COUNTROWS(fact_flu_survey_clean), fact_flu_survey_clean[seasonal_vaccine] = 1)
)

H1N1 Opportunity Gap (Unvaccinated) =
CALCULATE(COUNTROWS(fact_flu_survey_clean), fact_flu_survey_clean[h1n1_vaccine] = 0)
```

### Tableau Calculated Fields
```text
// H1N1 Uptake %
AVG([h1n1_vaccine])

// Seasonal Uptake %
AVG([seasonal_vaccine])

// Dual Uptake %
AVG([both_vaccines])

// P(H1N1 | Seasonal)
SUM(IF [seasonal_vaccine] = 1 AND [h1n1_vaccine] = 1 THEN 1 ELSE 0 END)
/
SUM(IF [seasonal_vaccine] = 1 THEN 1 ELSE 0 END)

// High-Risk Missing H1N1 Doctor Rec
SUM(IF [high_risk_flag] = 1 AND [doctor_recc_h1n1] = 0 THEN 1 ELSE 0 END)
```

## 3. Recommended 3-Page Layout

1. **Page 1 — Executive Overview / KPIs**
   - Top slicer bar (applied across all 3 pages): `age_group`, `hhs_geo_region`, `income_poverty`, `health_insurance_label`, `chronic_med_condition_label`
   - KPI cards: Total Respondents, H1N1 Uptake %, Seasonal Uptake %, Dual Uptake %, Doctor Rec H1N1 %
   - Charts: Dual vs. Single Uptake Matrix, Cross-Vaccine Conditional Conversion, Age Group Comparison, Healthcare Worker Callout
2. **Page 2 — Drivers & Perceptions**
   - Doctor Recommendation Lift (H1N1 & Seasonal) grouped bar chart
   - Clinical Care Gaps: High-risk adults (`chronic_med_condition = 1`, `child_under_6_months = 1`, `65+ Years`) with no doctor recommendation
   - Heatmaps: Perceived Effectiveness × Perceived Illness Risk (highlighting `3 = Don't know`)
   - Fear of Getting Sick from Vaccine + Preventive Behavior Index (0–7) trend chart
3. **Page 3 — Equity & Priority Outreach**
   - Horizontal bar charts with overall reference lines: `education`, `income_poverty`, `health_insurance_label`, `census_msa`, `race`, `hhs_geo_region`
   - Sortable outreach table (`hhs_geo_region` × `income_poverty` or `age_group`) ranked by H1N1 Opportunity Gap (unvaccinated count)
