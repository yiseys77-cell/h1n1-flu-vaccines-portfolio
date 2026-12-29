-- =============================================================================
-- 02_analytical_views.sql
-- Phase 1 & Phase 2: Reusable Analytical SQL Views for Reporting & BI
-- =============================================================================

-- 1. Executive KPI Overview
DROP VIEW IF EXISTS vw_kpi_overview;
CREATE VIEW vw_kpi_overview AS
SELECT
    COUNT(*) AS total_respondents,
    SUM(h1n1_vaccine) AS h1n1_vaccinated_n,
    ROUND(100.0 * AVG(h1n1_vaccine), 2) AS h1n1_uptake_pct,
    SUM(seasonal_vaccine) AS seasonal_vaccinated_n,
    ROUND(100.0 * AVG(seasonal_vaccine), 2) AS seasonal_uptake_pct,
    SUM(both_vaccines) AS both_vaccinated_n,
    ROUND(100.0 * AVG(both_vaccines), 2) AS dual_uptake_pct,
    SUM(any_vaccine) AS any_vaccinated_n,
    ROUND(100.0 * AVG(any_vaccine), 2) AS any_uptake_pct,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2) AS doc_recc_h1n1_pct_known,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_seasonal IS NOT NULL THEN doctor_recc_seasonal END), 2) AS doc_recc_seasonal_pct_known,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NULL THEN 1.0 ELSE 0.0 END), 2) AS doc_recc_missing_pct,
    ROUND(100.0 * AVG(health_insurance_missing), 2) AS health_insurance_missing_pct
FROM fact_flu_survey_clean;

-- 2. Dual vs. Single Uptake Matrix
DROP VIEW IF EXISTS vw_dual_uptake_matrix;
CREATE VIEW vw_dual_uptake_matrix AS
SELECT
    uptake_group,
    h1n1_vaccine,
    seasonal_vaccine,
    COUNT(*) AS respondents,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_flu_survey_clean), 2) AS pct_of_total
FROM fact_flu_survey_clean
GROUP BY uptake_group, h1n1_vaccine, seasonal_vaccine
ORDER BY respondents DESC;

-- 3. Uptake by Doctor Recommendation (H1N1 and Seasonal)
DROP VIEW IF EXISTS vw_doctor_recommendation;
CREATE VIEW vw_doctor_recommendation AS
SELECT
    'H1N1' AS vaccine_type,
    doctor_recc_h1n1_label AS recommendation_status,
    COUNT(*) AS respondents,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_flu_survey_clean), 2) AS share_of_total_pct,
    SUM(h1n1_vaccine) AS vaccinated_n,
    ROUND(100.0 * AVG(h1n1_vaccine), 2) AS uptake_pct
FROM fact_flu_survey_clean
GROUP BY doctor_recc_h1n1_label
UNION ALL
SELECT
    'Seasonal' AS vaccine_type,
    doctor_recc_seasonal_label AS recommendation_status,
    COUNT(*) AS respondents,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_flu_survey_clean), 2) AS share_of_total_pct,
    SUM(seasonal_vaccine) AS vaccinated_n,
    ROUND(100.0 * AVG(seasonal_vaccine), 2) AS uptake_pct
FROM fact_flu_survey_clean
GROUP BY doctor_recc_seasonal_label;

-- 4. High-Risk Groups Without Doctor Recommendation (Care Gap Analysis)
DROP VIEW IF EXISTS vw_high_risk_no_recc;
CREATE VIEW vw_high_risk_no_recc AS
SELECT
    risk_profile,
    age_group,
    COUNT(*) AS respondents,
    SUM(CASE WHEN doctor_recc_h1n1 = 0 THEN 1 ELSE 0 END) AS no_h1n1_recc_n,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN (1 - doctor_recc_h1n1) END), 2) AS no_h1n1_recc_pct_known,
    SUM(CASE WHEN doctor_recc_seasonal = 0 THEN 1 ELSE 0 END) AS no_seas_recc_n,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_seasonal IS NOT NULL THEN (1 - doctor_recc_seasonal) END), 2) AS no_seas_recc_pct_known,
    ROUND(100.0 * AVG(h1n1_vaccine), 2) AS h1n1_uptake_pct,
    ROUND(100.0 * AVG(seasonal_vaccine), 2) AS seasonal_uptake_pct
FROM fact_flu_survey_clean
GROUP BY risk_profile, age_group
ORDER BY risk_profile, age_group;

-- 5. Perceptions & Opinions vs. Uptake (Perception Gap)
DROP VIEW IF EXISTS vw_perceptions_summary;
CREATE VIEW vw_perceptions_summary AS
SELECT 'H1N1' AS vaccine_type, 'Perceived Effectiveness' AS dimension,
       COALESCE(opinion_h1n1_vacc_effective, -1) AS rating_code,
       opinion_h1n1_vacc_effective_label AS rating_label,
       COUNT(*) AS respondents,
       ROUND(100.0 * AVG(h1n1_vaccine), 2) AS uptake_pct
FROM fact_flu_survey_clean
GROUP BY opinion_h1n1_vacc_effective, opinion_h1n1_vacc_effective_label
UNION ALL
SELECT 'H1N1', 'Perceived Illness Risk',
       COALESCE(opinion_h1n1_risk, -1), opinion_h1n1_risk_label,
       COUNT(*), ROUND(100.0 * AVG(h1n1_vaccine), 2)
FROM fact_flu_survey_clean
GROUP BY opinion_h1n1_risk, opinion_h1n1_risk_label
UNION ALL
SELECT 'H1N1', 'Fear of Getting Sick from Vaccine',
       COALESCE(opinion_h1n1_sick_from_vacc, -1), opinion_h1n1_sick_from_vacc_label,
       COUNT(*), ROUND(100.0 * AVG(h1n1_vaccine), 2)
FROM fact_flu_survey_clean
GROUP BY opinion_h1n1_sick_from_vacc, opinion_h1n1_sick_from_vacc_label
UNION ALL
SELECT 'Seasonal', 'Perceived Effectiveness',
       COALESCE(opinion_seas_vacc_effective, -1), opinion_seas_vacc_effective_label,
       COUNT(*), ROUND(100.0 * AVG(seasonal_vaccine), 2)
FROM fact_flu_survey_clean
GROUP BY opinion_seas_vacc_effective, opinion_seas_vacc_effective_label
UNION ALL
SELECT 'Seasonal', 'Perceived Illness Risk',
       COALESCE(opinion_seas_risk, -1), opinion_seas_risk_label,
       COUNT(*), ROUND(100.0 * AVG(seasonal_vaccine), 2)
FROM fact_flu_survey_clean
GROUP BY opinion_seas_risk, opinion_seas_risk_label
UNION ALL
SELECT 'Seasonal', 'Fear of Getting Sick from Vaccine',
       COALESCE(opinion_seas_sick_from_vacc, -1), opinion_seas_sick_from_vacc_label,
       COUNT(*), ROUND(100.0 * AVG(seasonal_vaccine), 2)
FROM fact_flu_survey_clean
GROUP BY opinion_seas_sick_from_vacc, opinion_seas_sick_from_vacc_label;

-- 6. Preventive Behavior Index vs. Vaccination Uptake (complete 7-item respondents)
DROP VIEW IF EXISTS vw_behavioral_index;
CREATE VIEW vw_behavioral_index AS
SELECT
    behavioral_index_raw AS behavior_score,
    COUNT(*) AS respondents,
    ROUND(100.0 * AVG(h1n1_vaccine), 2) AS h1n1_uptake_pct,
    ROUND(100.0 * AVG(seasonal_vaccine), 2) AS seasonal_uptake_pct,
    ROUND(100.0 * AVG(both_vaccines), 2) AS dual_uptake_pct
FROM fact_flu_survey_clean
WHERE behavioral_answered_cnt = 7
GROUP BY behavioral_index_raw
ORDER BY behavioral_index_raw;

-- 7. Healthcare Worker Comparison
DROP VIEW IF EXISTS vw_health_worker_comparison;
CREATE VIEW vw_health_worker_comparison AS
SELECT
    health_worker_label,
    COUNT(*) AS respondents,
    ROUND(100.0 * AVG(h1n1_vaccine), 2) AS h1n1_uptake_pct,
    ROUND(100.0 * AVG(seasonal_vaccine), 2) AS seasonal_uptake_pct,
    ROUND(100.0 * AVG(both_vaccines), 2) AS dual_uptake_pct,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2) AS doc_recc_h1n1_pct,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_seasonal IS NOT NULL THEN doctor_recc_seasonal END), 2) AS doc_recc_seasonal_pct,
    ROUND(AVG(CASE WHEN behavioral_answered_cnt = 7 THEN behavioral_index_raw END), 2) AS avg_behavioral_score
FROM fact_flu_survey_clean
GROUP BY health_worker_label
ORDER BY respondents DESC;

-- 8. Insurance Coverage & Missingness Impact
DROP VIEW IF EXISTS vw_insurance_coverage;
CREATE VIEW vw_insurance_coverage AS
SELECT
    health_insurance_label,
    COUNT(*) AS respondents,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM fact_flu_survey_clean), 2) AS share_pct,
    ROUND(100.0 * AVG(h1n1_vaccine), 2) AS h1n1_uptake_pct,
    ROUND(100.0 * AVG(seasonal_vaccine), 2) AS seasonal_uptake_pct,
    ROUND(100.0 * AVG(both_vaccines), 2) AS dual_uptake_pct,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2) AS doc_recc_h1n1_pct
FROM fact_flu_survey_clean
GROUP BY health_insurance_label
ORDER BY respondents DESC;

-- 9. Chronic Medical Condition Summary
DROP VIEW IF EXISTS vw_chronic_conditions;
CREATE VIEW vw_chronic_conditions AS
SELECT
    chronic_med_condition_label,
    COUNT(*) AS respondents,
    ROUND(100.0 * AVG(h1n1_vaccine), 2) AS h1n1_uptake_pct,
    ROUND(100.0 * AVG(seasonal_vaccine), 2) AS seasonal_uptake_pct,
    ROUND(100.0 * AVG(both_vaccines), 2) AS dual_uptake_pct,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2) AS doc_recc_h1n1_pct,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_seasonal IS NOT NULL THEN doctor_recc_seasonal END), 2) AS doc_recc_seasonal_pct
FROM fact_flu_survey_clean
GROUP BY chronic_med_condition_label
ORDER BY respondents DESC;

-- 10. Demographic & Socioeconomic Equity Breakdown
DROP VIEW IF EXISTS vw_demographics_equity;
CREATE VIEW vw_demographics_equity AS
SELECT 'age_group' AS dimension, age_group AS category, COUNT(*) AS respondents,
       ROUND(100.0 * AVG(h1n1_vaccine), 2) AS h1n1_uptake_pct,
       ROUND(100.0 * AVG(seasonal_vaccine), 2) AS seasonal_uptake_pct,
       ROUND(100.0 * AVG(both_vaccines), 2) AS dual_uptake_pct,
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2) AS doc_recc_h1n1_pct
FROM fact_flu_survey_clean GROUP BY age_group
UNION ALL
SELECT 'education', education, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY education
UNION ALL
SELECT 'income_poverty', income_poverty, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY income_poverty
UNION ALL
SELECT 'race', race, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY race
UNION ALL
SELECT 'sex', sex, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY sex
UNION ALL
SELECT 'census_msa', census_msa, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY census_msa
UNION ALL
SELECT 'hhs_geo_region', hhs_geo_region, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY hhs_geo_region
UNION ALL
SELECT 'marital_status', marital_status, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY marital_status
UNION ALL
SELECT 'rent_or_own', rent_or_own, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY rent_or_own
UNION ALL
SELECT 'employment_status', employment_status, COUNT(*),
       ROUND(100.0 * AVG(h1n1_vaccine), 2), ROUND(100.0 * AVG(seasonal_vaccine), 2),
       ROUND(100.0 * AVG(both_vaccines), 2),
       ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2)
FROM fact_flu_survey_clean GROUP BY employment_status;

-- 11. Region x MSA Equity Matrix
DROP VIEW IF EXISTS vw_region_msa_summary;
CREATE VIEW vw_region_msa_summary AS
SELECT
    hhs_geo_region,
    census_msa,
    COUNT(*) AS respondents,
    ROUND(100.0 * AVG(h1n1_vaccine), 2) AS h1n1_uptake_pct,
    ROUND(100.0 * AVG(seasonal_vaccine), 2) AS seasonal_uptake_pct,
    ROUND(100.0 * AVG(both_vaccines), 2) AS dual_uptake_pct,
    ROUND(100.0 * AVG(CASE WHEN doctor_recc_h1n1 IS NOT NULL THEN doctor_recc_h1n1 END), 2) AS doc_recc_h1n1_pct
FROM fact_flu_survey_clean
GROUP BY hhs_geo_region, census_msa
ORDER BY hhs_geo_region, census_msa;
