# H1N1 & Seasonal Flu Vaccination Uptake — End-to-End Analytics & ML Portfolio

An end-to-end public-health analytics, SQL data-engineering, machine learning, and executive dashboarding project built on the **National 2009 H1N1 Flu Survey (NHFS)** (**26,707 respondents × 38 columns**).

> **Executive Takeaway:** A doctor's recommendation is the **single strongest modifiable lever** for vaccination (+39.6 pp lift for H1N1, **3.90× RR**; +39.2 pp for Seasonal, **2.13× RR**) — yet **67.4%** of adults with chronic conditions, **67.0%** with infants under 6 months, and **5,997 of 7,738 (77.5%) "Seasonal Only" adults** received **no H1N1 recommendation**. Paired with calibrated `HistGradientBoosting` classifiers (**H1N1 ROC-AUC 0.8635 / PR-AUC 0.6934**; **Seasonal ROC-AUC 0.8622 / PR-AUC 0.8415**), these insights pinpoint exact high-ROI outreach segments.

---

## 1. Repository Structure (5-Minute Tour)

```text
h1n1-flu-vaccines-portfolio/
├── README.md                                  # Executive overview, findings & recommendations
├── requirements.txt                           # Python dependencies
├── data/
│   ├── raw/H1N1_Flu_Vaccines.csv              # Raw NHFS dataset (26,707 × 38)
│   └── processed/
│       ├── h1n1_flu.db                        # SQLite DB (raw, cleaned table + 11 analytical views)
│       ├── h1n1_flu_cleaned.csv               # Cleaned BI/analytics-ready table (26,707 × 62)
│       ├── h1n1_audit_and_summary.xlsx        # 12-tab formatted Excel audit & KPI workbook
│       └── bi_exports/                        # CSV exports of all SQL views + test predictions
├── sql/
│   ├── 01_schema_and_cleaning.sql             # Logical schema, data dictionary & deliberate cleaning
│   └── 02_analytical_views.sql                # 11 reusable analytical SQL views
├── src/
│   ├── 01_data_audit_and_pipeline.py          # Phase 1: audit, SQLite execution, Excel & BI exports
│   ├── 02_eda_analysis.py                     # Phase 2: statistical tests & 6 publication figures
│   ├── 03_modeling_pipeline.py                # Phase 3: leakage-free CV, models, CIs, error analysis
│   └── 04_build_dashboard.py                  # Phase 4: offline interactive 3-page HTML + PNGs + PDF
├── notebooks/
│   └── h1n1_flu_analysis_summary.ipynb        # Executive walkthrough notebook (SQL + EDA + ML)
├── outputs/
│   ├── figures/                               # 10 high-res EDA & ML evaluation PNGs
│   └── metrics/                               # Verified JSON outputs (audit, EDA, modeling)
└── dashboard/
    ├── index.html                             # Self-contained interactive 3-page dashboard (open in browser)
    ├── dashboard_page1_overview.png           # High-res Executive Overview export
    ├── dashboard_page2_drivers.png            # High-res Drivers & Perceptions export
    ├── dashboard_page3_equity.png             # High-res Equity & Targeting export
    ├── H1N1_Flu_Vaccines_Dashboard.pdf        # Combined 3-page executive PDF
    └── TABLEAU_POWERBI_GUIDE.md               # DAX/Tableau formulas & build blueprint
```

---

## 2. Dataset Overview & Phase 1 Audit Findings

- **Rows / Columns:** 26,707 respondents × 38 fields (`respondent_id` = unique PK; **0 duplicate rows**, **0 missing targets**).
- **Targets:**
  - `h1n1_vaccine`: **5,674 positive (21.25%)** — imbalanced binary target
  - `seasonal_vaccine`: **12,435 positive (46.56%)** — near-balanced binary target
  - Combined `uptake_group`: **Neither 49.78%** (13,295) · **Seasonal Only 28.97%** (7,738) · **Both 17.59%** (4,697) · **H1N1 Only 3.66%** (977)
- **Why we never blindly drop missing rows:**
  - Calling `dropna()` across all columns would destroy **20,270 rows (75.90%)**. Even dropping only missing `health_insurance`, `employment_industry`, or `employment_occupation` discards **72.47%** of respondents.
  - Worse, missingness is strongly **Missing Not At Random (MNAR)**:
    - `health_insurance` missing (**45.96%**, n=12,274): H1N1 uptake is **11.28%** vs. **29.72%** when observed.
    - `doctor_recc_h1n1` & `doctor_recc_seasonal` are **100% identically missing** (**8.09%**, n=2,160): H1N1 uptake is **8.56%** vs. **22.36%** when observed.
- **Data quality polish:** Standardized the NHFS spelling/double-space quirk in `census_msa` (`"MSA, Not Principle  City"` → `"MSA, Not Principal City"`), built explicit `"Unknown / Not Applicable"` & `"Missing / Not Reported"` buckets in SQL, and tracked indicator flags for ML.

![Missingness Audit](outputs/figures/eda_01_missingness_bias.png)

---

## 3. Phase 2: Key Public-Health Findings

### Q1. Doctor Recommendation Impact & Care Gaps
- **H1N1:** **53.2%** uptake with doctor recommendation vs. **13.6%** without (**+39.6 pp lift, 3.90× RR**).
- **Seasonal:** **73.8%** uptake with recommendation vs. **34.6%** without (**+39.2 pp lift, 2.13× RR**).
- **Care gaps (% of known responses with NO doctor recommendation):**
  - Chronic medical condition (n=7,290): **67.4%** missing H1N1 rec · **50.9%** missing seasonal rec
  - Child < 6 months contact (n=2,138): **67.0%** missing H1N1 rec · **61.2%** missing seasonal rec
  - Age 65+ (n=6,843): **77.6%** missing H1N1 rec · **55.3%** missing seasonal rec
  - Uninsured (n=1,736): **83.3%** missing H1N1 rec · **80.6%** missing seasonal rec

![Doctor Recommendation & Care Gaps](outputs/figures/eda_02_doctor_recc_and_care_gaps.png)

### Q2. Beliefs vs. Behavior (Perception Gap & the `3 = Don't Know` Nuance)
- Perceived vaccine effectiveness and illness risk strongly separate vaccinated vs. unvaccinated adults, peaking at **60.7%** H1N1 uptake and **80.1%–85.5%** seasonal uptake in the top effectiveness/risk cells.
- **Critical survey coding insight:** Rating `3 = Don't know` sits *in the middle* of the 1–5 scale, creating non-monotonic patterns—especially on `opinion_*_sick_from_vacc`, where `"Don't know"` yields the **lowest** uptake (7.6% H1N1 / ~18% Seasonal). One-hot encoding beats numeric ordinal encoding in cross-validation for both targets.

![Perception Gap Heatmaps](outputs/figures/eda_03_perception_gap_heatmaps.png)

### Q3. Preventive Behaviors & Healthcare Workers
- Preventive behavior index (0–7 items) shows a modest positive rank correlation: H1N1 ρ = **0.0747**, Seasonal ρ = **0.1239**.
- **Healthcare workers** substantially outperform the general public: **40.95% vs. 18.88%** for H1N1 (**+22.07 pp**) and **64.71% vs. 44.56%** for Seasonal (**+20.15 pp**). Even after controlling for doctor recommendation and beliefs in Logistic Regression, `health_worker = 1` carries **OR = 2.18×** (H1N1) and **1.83×** (Seasonal).

### Q4. Demographics, Access & Inequality
- **Insurance:** Insured (**31.8%** H1N1 / **53.8%** Seasonal) vs. Uninsured (**14.7% / 22.9%**) vs. Unknown (**11.3% / 42.4%**).
- **Income:** `> $75,000` (**25.3% / 49.7%**) vs. Below Poverty (**19.1% / 36.3%**).
- **Education:** College Graduate (**24.6% / 51.1%**) vs. `< 12 Years` (**16.7% / 40.1%**).
- **Age:** Seasonal rises steeply (`18–34`: **28.5%** → `65+`: **67.4%**), while H1N1 stays relatively flat (**19.0%–24.3%**).
- **Race:** Black H1N1 uptake is **14.9%** (vs. White **21.9%**, Other/Multiple **21.7%**, Hispanic **20.8%**).
- **Geography:** HHS regions span **17.1%** (`dqpwygqj`) to **25.9%** (`bhuqouqj`) on H1N1; `census_msa` differs minimally on H1N1 (**21.2%–21.4%**).

### Q5. Dual vs. Single Uptake (The Warm Conversion Segment)
- Among **H1N1 recipients**, **82.78%** also got the seasonal flu shot (`P(Seasonal | H1N1)`).
- Among **Seasonal recipients**, only **37.77%** also got the H1N1 shot (`P(H1N1 | Seasonal)`, φ = **0.3771**, p < 0.001).
- **5,997 of 7,738 (77.5%) "Seasonal Only" adults** received **no H1N1 doctor recommendation**—a ready-made warm audience already open to flu vaccination.

![Dual Uptake Matrix](outputs/figures/eda_06_dual_uptake_matrix.png)

---

## 4. Phase 3: Predictive Classification Results

Two dedicated binary classification pipelines were built inside leakage-free scikit-learn `ColumnTransformer` + `Pipeline` objects:
- **Strict leakage prevention:** 80/20 stratified split per target (`n_train = 21,365`, `n_test = 5,342`) **before** any imputation/scaling/encoding. Both `respondent_id` and the alternate vaccine target are strictly excluded.
- **Encoding ablation (5-fold CV, Logistic Regression):** One-hot encoding of `opinion_*` outperformed numeric ordinal encoding on both **H1N1** (ROC **0.8643** / PR **0.6817** vs. 0.8622 / 0.6771) and **Seasonal** (ROC **0.8583** / PR **0.8374** vs. 0.8544 / 0.8337).
- **Threshold tuning:** F1-optimal thresholds were selected strictly from **out-of-fold training probabilities** (no test-set peeking).

### H1N1 Vaccine (21.25% Positive — Holdout Test Set, n = 5,342)

| Model | CV ROC-AUC | Test ROC-AUC (95% CI) | Test PR-AUC (95% CI) | F1 @0.50 | F1 @Tuned | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority) | 0.5000 | 0.5000 | 0.2125 | 0.0000 | 0.0000 | 0.2125 |
| Logistic Regression | 0.8644 | 0.8566 (0.843–0.869) | 0.6769 (0.650–0.706) | 0.5914 | 0.6222 (@0.295) | 0.1096 |
| LR (Balanced) | 0.8646 | 0.8572 (0.843–0.869) | 0.6723 (0.644–0.701) | 0.6015 | 0.6254 (@0.636) | 0.1497 |
| Random Forest | 0.8625 | 0.8554 (0.842–0.868) | 0.6727 (0.643–0.700) | 0.5225 | 0.6174 (@0.315) | 0.1127 |
| Gradient Boosting | 0.8645 | 0.8564 (0.843–0.868) | 0.6739 (0.645–0.702) | 0.5757 | 0.6229 (@0.300) | 0.1099 |
| **HistGradientBoosting** | **0.8684** | **0.8635 (0.850–0.875)** | **0.6934 (0.666–0.720)** | **0.5898** | **0.6319 (@0.296)** | **0.1066** |

### Seasonal Vaccine (46.56% Positive — Holdout Test Set, n = 5,342)

| Model | CV ROC-AUC | Test ROC-AUC (95% CI) | Test PR-AUC (95% CI) | F1 @0.50 | F1 @Tuned | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority) | 0.5000 | 0.5000 | 0.4656 | 0.0000 | 0.0000 | 0.4656 |
| Logistic Regression | 0.8584 | 0.8614 (0.852–0.871) | 0.8402 (0.825–0.855) | 0.7639 | 0.7745 (@0.416) | 0.1500 |
| LR (Balanced) | 0.8585 | 0.8615 (0.852–0.871) | 0.8403 (0.825–0.855) | 0.7680 | 0.7759 (@0.438) | 0.1501 |
| Random Forest | 0.8551 | 0.8574 (0.848–0.867) | 0.8330 (0.818–0.847) | 0.7563 | 0.7767 (@0.430) | 0.1566 |
| Gradient Boosting | 0.8580 | 0.8586 (0.849–0.869) | 0.8379 (0.822–0.852) | 0.7556 | 0.7762 (@0.378) | 0.1524 |
| **HistGradientBoosting** | **0.8612** | **0.8622 (0.852–0.872)** | **0.8415 (0.827–0.856)** | **0.7622** | **0.7732 (@0.377)** | **0.1500** |

### Interpretability & Error Analysis
- **Top Permutation Predictors (`HistGradientBoosting`):**
  - *H1N1:* `doctor_recc_h1n1` (−0.0852 ROC drop), `health_insurance` (−0.0586, largely via the MNAR missing indicator), `opinion_h1n1_risk` (−0.0322), `opinion_h1n1_vacc_effective` (−0.0282).
  - *Seasonal:* `opinion_seas_risk` (−0.0603), `opinion_seas_vacc_effective` (−0.0491), `doctor_recc_seasonal` (−0.0469), `age_group` (−0.0307).
- **Key Logistic Regression Odds Ratios (H1N1):** `doctor_recc_h1n1 = 1` (**OR = 6.73×**), `opinion_h1n1_vacc_effective = 5` (**2.56×**), `health_insurance = 1` (**2.26×**), `health_worker = 1` (**2.18×**), `missingindicator_health_insurance` (**OR = 0.18×**).
- **Where survey models struggle (Slice Error Analysis):** On H1N1, false-negative rates spike among **Unknown insurance (54.6%)**, **Uninsured (50.0%)**, **Black respondents (58.2%, ROC 0.792)**, and **Below Poverty (48.4%, ROC 0.785)**—compared to only **23.2%** among insured adults. False negatives averaged only **19.5%** doctor recommendation (vs. **71.0%** for true positives), suggesting unmeasured vaccination channels (workplace clinics, retail pharmacies, school/community drives).

![ROC and PR Curves](outputs/figures/ml_01_roc_and_pr_curves.png)
![Feature Importance & Odds Ratios](outputs/figures/ml_03_feature_importance_and_odds_ratios.png)

---

## 5. Phase 4: Interactive 3-Page Dashboard

Open [`dashboard/index.html`](dashboard/index.html) directly in any browser (zero external CDN dependencies; all 26,707 records are compactly embedded for instant real-time cross-filtering across `age_group`, `hhs_geo_region`, `income_poverty`, `health_insurance`, and `chronic_med_condition`).

- **Static exports:** [`dashboard/H1N1_Flu_Vaccines_Dashboard.pdf`](dashboard/H1N1_Flu_Vaccines_Dashboard.pdf) + 3 high-res PNG pages
- **BI blueprint:** [`dashboard/TABLEAU_POWERBI_GUIDE.md`](dashboard/TABLEAU_POWERBI_GUIDE.md) with DAX & Tableau calculated fields

![Dashboard Overview](dashboard/dashboard_page1_overview.png)

---

## 6. Strategic Public-Health Recommendations

1. **Bundle H1N1 recommendations into every seasonal flu visit:** 5,997 of 7,738 "Seasonal Only" adults (77.5%) never received an H1N1 recommendation. Default EHR co-recommendation prompts capture the single warmest conversion cohort.
2. **Close the high-risk clinical recommendation gap:** Two-thirds of adults with chronic medical conditions (67.4%) or infants < 6 months (67.0%) lacked an H1N1 recommendation. Automated pre-visit alerts targeting these groups unlock high-impact risk reduction.
3. **Target `"Don't know"` belief segments rather than just "hesitant" adults:** Respondents answering `3 = Don't know` on side-effect worry have the *lowest* uptake in the survey—indicating an **information-access gap**, best addressed with plain-language provider FAQs and trusted community messengers.
4. **Prioritize uninsured, lower-income, and low-uptake regional outreach:** Uninsured adults face a 17+ pp H1N1 gap (14.7% vs. 31.8%) and an 83.3% missing-recommendation rate. Mobile clinics, workplace/pharmacy campaigns, and community health centers in lagging regions (e.g., `dqpwygqj` at 17.1%, `lzgpxyit` at 18.0%) reduce structural friction not solved by messaging alone.
5. **Deploy calibrated targeting thresholds (~0.30 for H1N1):** Using the tuned threshold boosts H1N1 recall from **49.8% → 67.8%** (capturing **205 additional true positives** per 5,342 adults) while maintaining **59.1%** precision—far more efficient than blanket outreach.

---

## 7. How to Reproduce

```bash
pip install -r requirements.txt
python src/01_data_audit_and_pipeline.py
python src/02_eda_analysis.py
python src/03_modeling_pipeline.py
python src/04_build_dashboard.py
```
