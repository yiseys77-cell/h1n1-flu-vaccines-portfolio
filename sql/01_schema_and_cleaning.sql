-- =============================================================================
-- 01_schema_and_cleaning.sql
-- Phase 1: Schema Modeling, Logical Attribute Groups & Deliberate Cleaning
-- Database: SQLite (compatible patterns for PostgreSQL / DuckDB / BigQuery)
-- Source: raw_flu_survey (26,707 rows x 38 columns; PK = respondent_id)
-- =============================================================================

-- 1. Metadata table documenting logical field groups & missing-value strategy
DROP TABLE IF EXISTS dim_field_groups;
CREATE TABLE dim_field_groups (
    column_name        TEXT PRIMARY KEY,
    logical_group      TEXT NOT NULL,
    data_type          TEXT NOT NULL,
    missing_strategy   TEXT NOT NULL,
    description        TEXT NOT NULL
);

INSERT INTO dim_field_groups (column_name, logical_group, data_type, missing_strategy, description) VALUES
('respondent_id', 'Primary Key', 'INTEGER', 'No missing values (PK)', 'Unique respondent identifier'),
('h1n1_vaccine', 'Targets', 'BINARY (0/1)', 'No missing values', 'Received H1N1 flu vaccine (21.25% positive)'),
('seasonal_vaccine', 'Targets', 'BINARY (0/1)', 'No missing values', 'Received seasonal flu vaccine (46.56% positive)'),
('doctor_recc_h1n1', 'Doctor Rec & Clinical', 'BINARY (0/1)', 'Keep Missing bucket in SQL; indicator + impute in ML', 'Doctor recommended H1N1 vaccine'),
('doctor_recc_seasonal', 'Doctor Rec & Clinical', 'BINARY (0/1)', 'Keep Missing bucket in SQL; indicator + impute in ML', 'Doctor recommended seasonal vaccine'),
('chronic_med_condition', 'Doctor Rec & Clinical', 'BINARY (0/1)', 'Keep Missing bucket in SQL; mode/indicator in ML', 'Has chronic medical condition'),
('child_under_6_months', 'Doctor Rec & Clinical', 'BINARY (0/1)', 'Keep Missing bucket in SQL; mode/indicator in ML', 'Regular close contact with child under 6 months'),
('health_worker', 'Doctor Rec & Clinical', 'BINARY (0/1)', 'Keep Missing bucket in SQL; mode/indicator in ML', 'Respondent is a healthcare worker'),
('health_insurance', 'Doctor Rec & Clinical', 'BINARY (0/1)', 'Explicit Unknown / Not Reported bucket (~46% missing)', 'Has health insurance coverage'),
('h1n1_concern', 'Perceptions & Opinions', 'ORDINAL (0-3)', 'Keep Missing in SQL; median + indicator in ML', 'Level of concern about H1N1 flu'),
('h1n1_knowledge', 'Perceptions & Opinions', 'ORDINAL (0-2)', 'Keep Missing in SQL; median + indicator in ML', 'Level of knowledge about H1N1 flu'),
('opinion_h1n1_vacc_effective', 'Perceptions & Opinions', 'ORDINAL (1-5; 3=DK)', 'Explicit Missing bucket; compare ordinal vs one-hot in ML', 'Perceived H1N1 vaccine effectiveness'),
('opinion_h1n1_risk', 'Perceptions & Opinions', 'ORDINAL (1-5; 3=DK)', 'Explicit Missing bucket; compare ordinal vs one-hot in ML', 'Perceived risk of catching H1N1 without vaccine'),
('opinion_h1n1_sick_from_vacc', 'Perceptions & Opinions', 'ORDINAL (1-5; 3=DK)', 'Explicit Missing bucket; compare ordinal vs one-hot in ML', 'Worry about getting sick from H1N1 vaccine'),
('opinion_seas_vacc_effective', 'Perceptions & Opinions', 'ORDINAL (1-5; 3=DK)', 'Explicit Missing bucket; compare ordinal vs one-hot in ML', 'Perceived seasonal vaccine effectiveness'),
('opinion_seas_risk', 'Perceptions & Opinions', 'ORDINAL (1-5; 3=DK)', 'Explicit Missing bucket; compare ordinal vs one-hot in ML', 'Perceived risk of catching seasonal flu without vaccine'),
('opinion_seas_sick_from_vacc', 'Perceptions & Opinions', 'ORDINAL (1-5; 3=DK)', 'Explicit Missing bucket; compare ordinal vs one-hot in ML', 'Worry about getting sick from seasonal vaccine'),
('behavioral_antiviral_meds', 'Preventive Behaviors', 'BINARY (0/1)', 'Mode (0) for index calc; track missingness', 'Taken antiviral medications'),
('behavioral_avoidance', 'Preventive Behaviors', 'BINARY (0/1)', 'Mode (1) for index calc; track missingness', 'Avoided close contact with sick people'),
('behavioral_face_mask', 'Preventive Behaviors', 'BINARY (0/1)', 'Mode (0) for index calc; track missingness', 'Bought a face mask'),
('behavioral_wash_hands', 'Preventive Behaviors', 'BINARY (0/1)', 'Mode (1) for index calc; track missingness', 'Washed hands frequently or used sanitizer'),
('behavioral_large_gatherings', 'Preventive Behaviors', 'BINARY (0/1)', 'Mode (0) for index calc; track missingness', 'Reduced time at large gatherings'),
('behavioral_outside_home', 'Preventive Behaviors', 'BINARY (0/1)', 'Mode (0) for index calc; track missingness', 'Reduced contact with people outside household'),
('behavioral_touch_face', 'Preventive Behaviors', 'BINARY (0/1)', 'Mode (1) for index calc; track missingness', 'Avoided touching eyes, nose, or mouth'),
('age_group', 'Demographics & Household', 'CATEGORICAL', 'No missing values', 'Age bracket of respondent'),
('education', 'Demographics & Household', 'CATEGORICAL', 'Unknown / Not Reported bucket', 'Highest education level'),
('race', 'Demographics & Household', 'CATEGORICAL', 'No missing values', 'Race/ethnicity category'),
('sex', 'Demographics & Household', 'CATEGORICAL', 'No missing values', 'Sex of respondent'),
('income_poverty', 'Demographics & Household', 'CATEGORICAL', 'Unknown / Not Reported bucket (~16.6% missing)', 'Household income relative to poverty threshold'),
('marital_status', 'Demographics & Household', 'CATEGORICAL', 'Unknown / Not Reported bucket', 'Marital status'),
('rent_or_own', 'Demographics & Household', 'CATEGORICAL', 'Unknown / Not Reported bucket', 'Housing tenure (Own vs Rent)'),
('employment_status', 'Demographics & Household', 'CATEGORICAL', 'Unknown / Not Reported bucket', 'Labor force / employment status'),
('hhs_geo_region', 'Demographics & Household', 'CATEGORICAL', 'No missing values', 'Anonymized HHS geographic region (10 regions)'),
('census_msa', 'Demographics & Household', 'CATEGORICAL', 'Standardize spelling & double spaces', 'Metropolitan Statistical Area classification'),
('household_adults', 'Demographics & Household', 'COUNT (0-3)', 'Keep Missing in SQL; median in ML', 'Number of other adults in household (top-coded at 3)'),
('household_children', 'Demographics & Household', 'COUNT (0-3)', 'Keep Missing in SQL; median in ML', 'Number of children in household (top-coded at 3)'),
('employment_industry', 'Demographics & Household', 'CATEGORICAL', 'Unknown / Not Applicable (~49.9% missing)', 'Anonymized employment industry'),
('employment_occupation', 'Demographics & Household', 'CATEGORICAL', 'Unknown / Not Applicable (~50.4% missing)', 'Anonymized employment occupation');

-- 2. Cleaned, analytics-ready master table preserving all 26,707 rows
DROP TABLE IF EXISTS fact_flu_survey_clean;
CREATE TABLE fact_flu_survey_clean AS
SELECT
    -- Primary key
    CAST(respondent_id AS INTEGER) AS respondent_id,

    -- Targets & combined uptake flag
    CAST(h1n1_vaccine AS INTEGER) AS h1n1_vaccine,
    CAST(seasonal_vaccine AS INTEGER) AS seasonal_vaccine,
    CASE
        WHEN h1n1_vaccine = 1 AND seasonal_vaccine = 1 THEN 'Both Vaccines'
        WHEN h1n1_vaccine = 1 AND seasonal_vaccine = 0 THEN 'H1N1 Only'
        WHEN h1n1_vaccine = 0 AND seasonal_vaccine = 1 THEN 'Seasonal Only'
        ELSE 'Neither'
    END AS uptake_group,
    CASE WHEN h1n1_vaccine = 1 OR seasonal_vaccine = 1 THEN 1 ELSE 0 END AS any_vaccine,
    CASE WHEN h1n1_vaccine = 1 AND seasonal_vaccine = 1 THEN 1 ELSE 0 END AS both_vaccines,

    -- Doctor recommendations & clinical/risk flags (explicit status labels for SQL BI)
    CAST(doctor_recc_h1n1 AS INTEGER) AS doctor_recc_h1n1,
    CASE
        WHEN doctor_recc_h1n1 = 1 THEN 'Yes'
        WHEN doctor_recc_h1n1 = 0 THEN 'No'
        ELSE 'Missing / Not Reported'
    END AS doctor_recc_h1n1_label,
    CAST(doctor_recc_seasonal AS INTEGER) AS doctor_recc_seasonal,
    CASE
        WHEN doctor_recc_seasonal = 1 THEN 'Yes'
        WHEN doctor_recc_seasonal = 0 THEN 'No'
        ELSE 'Missing / Not Reported'
    END AS doctor_recc_seasonal_label,
    CAST(chronic_med_condition AS INTEGER) AS chronic_med_condition,
    CASE
        WHEN chronic_med_condition = 1 THEN 'Yes'
        WHEN chronic_med_condition = 0 THEN 'No'
        ELSE 'Unknown / Not Reported'
    END AS chronic_med_condition_label,
    CAST(child_under_6_months AS INTEGER) AS child_under_6_months,
    CASE
        WHEN child_under_6_months = 1 THEN 'Yes'
        WHEN child_under_6_months = 0 THEN 'No'
        ELSE 'Unknown / Not Reported'
    END AS child_under_6_months_label,
    CAST(health_worker AS INTEGER) AS health_worker,
    CASE
        WHEN health_worker = 1 THEN 'Healthcare Worker'
        WHEN health_worker = 0 THEN 'Non-Healthcare Worker'
        ELSE 'Unknown / Not Reported'
    END AS health_worker_label,
    CAST(health_insurance AS INTEGER) AS health_insurance,
    CASE
        WHEN health_insurance = 1 THEN 'Insured'
        WHEN health_insurance = 0 THEN 'Uninsured'
        ELSE 'Unknown / Not Reported'
    END AS health_insurance_label,
    CASE WHEN health_insurance IS NULL THEN 1 ELSE 0 END AS health_insurance_missing,
    CASE
        WHEN chronic_med_condition = 1 OR child_under_6_months = 1 THEN 1
        ELSE 0
    END AS high_risk_flag,
    CASE
        WHEN chronic_med_condition = 1 AND child_under_6_months = 1 THEN 'Chronic Condition & Infant <6m'
        WHEN chronic_med_condition = 1 THEN 'Chronic Condition Only'
        WHEN child_under_6_months = 1 THEN 'Infant <6m Only'
        WHEN chronic_med_condition = 0 AND child_under_6_months = 0 THEN 'Neither Risk Factor'
        ELSE 'Unknown Risk Status'
    END AS risk_profile,

    -- Perceptions & Opinions (raw codes + readable labels noting 3 = Don't know)
    CAST(h1n1_concern AS INTEGER) AS h1n1_concern,
    CASE h1n1_concern
        WHEN 0 THEN '0 - Not at all concerned'
        WHEN 1 THEN '1 - Not very concerned'
        WHEN 2 THEN '2 - Somewhat concerned'
        WHEN 3 THEN '3 - Very concerned'
        ELSE 'Missing'
    END AS h1n1_concern_label,
    CAST(h1n1_knowledge AS INTEGER) AS h1n1_knowledge,
    CASE h1n1_knowledge
        WHEN 0 THEN '0 - No knowledge'
        WHEN 1 THEN '1 - A little knowledge'
        WHEN 2 THEN '2 - A lot of knowledge'
        ELSE 'Missing'
    END AS h1n1_knowledge_label,

    CAST(opinion_h1n1_vacc_effective AS INTEGER) AS opinion_h1n1_vacc_effective,
    CASE opinion_h1n1_vacc_effective
        WHEN 1 THEN '1 - Not at all effective'
        WHEN 2 THEN '2 - Not very effective'
        WHEN 3 THEN '3 - Don''t know'
        WHEN 4 THEN '4 - Somewhat effective'
        WHEN 5 THEN '5 - Very effective'
        ELSE 'Missing'
    END AS opinion_h1n1_vacc_effective_label,
    CAST(opinion_h1n1_risk AS INTEGER) AS opinion_h1n1_risk,
    CASE opinion_h1n1_risk
        WHEN 1 THEN '1 - Very low'
        WHEN 2 THEN '2 - Somewhat low'
        WHEN 3 THEN '3 - Don''t know'
        WHEN 4 THEN '4 - Somewhat high'
        WHEN 5 THEN '5 - Very high'
        ELSE 'Missing'
    END AS opinion_h1n1_risk_label,
    CAST(opinion_h1n1_sick_from_vacc AS INTEGER) AS opinion_h1n1_sick_from_vacc,
    CASE opinion_h1n1_sick_from_vacc
        WHEN 1 THEN '1 - Not at all worried'
        WHEN 2 THEN '2 - Not very worried'
        WHEN 3 THEN '3 - Don''t know'
        WHEN 4 THEN '4 - Somewhat worried'
        WHEN 5 THEN '5 - Very worried'
        ELSE 'Missing'
    END AS opinion_h1n1_sick_from_vacc_label,

    CAST(opinion_seas_vacc_effective AS INTEGER) AS opinion_seas_vacc_effective,
    CASE opinion_seas_vacc_effective
        WHEN 1 THEN '1 - Not at all effective'
        WHEN 2 THEN '2 - Not very effective'
        WHEN 3 THEN '3 - Don''t know'
        WHEN 4 THEN '4 - Somewhat effective'
        WHEN 5 THEN '5 - Very effective'
        ELSE 'Missing'
    END AS opinion_seas_vacc_effective_label,
    CAST(opinion_seas_risk AS INTEGER) AS opinion_seas_risk,
    CASE opinion_seas_risk
        WHEN 1 THEN '1 - Very low'
        WHEN 2 THEN '2 - Somewhat low'
        WHEN 3 THEN '3 - Don''t know'
        WHEN 4 THEN '4 - Somewhat high'
        WHEN 5 THEN '5 - Very high'
        ELSE 'Missing'
    END AS opinion_seas_risk_label,
    CAST(opinion_seas_sick_from_vacc AS INTEGER) AS opinion_seas_sick_from_vacc,
    CASE opinion_seas_sick_from_vacc
        WHEN 1 THEN '1 - Not at all worried'
        WHEN 2 THEN '2 - Not very worried'
        WHEN 3 THEN '3 - Don''t know'
        WHEN 4 THEN '4 - Somewhat worried'
        WHEN 5 THEN '5 - Very worried'
        ELSE 'Missing'
    END AS opinion_seas_sick_from_vacc_label,

    -- Preventive behaviors (7 flags + observed count & answered count)
    CAST(behavioral_antiviral_meds AS INTEGER) AS behavioral_antiviral_meds,
    CAST(behavioral_avoidance AS INTEGER) AS behavioral_avoidance,
    CAST(behavioral_face_mask AS INTEGER) AS behavioral_face_mask,
    CAST(behavioral_wash_hands AS INTEGER) AS behavioral_wash_hands,
    CAST(behavioral_large_gatherings AS INTEGER) AS behavioral_large_gatherings,
    CAST(behavioral_outside_home AS INTEGER) AS behavioral_outside_home,
    CAST(behavioral_touch_face AS INTEGER) AS behavioral_touch_face,
    (COALESCE(behavioral_antiviral_meds, 0)
     + COALESCE(behavioral_avoidance, 0)
     + COALESCE(behavioral_face_mask, 0)
     + COALESCE(behavioral_wash_hands, 0)
     + COALESCE(behavioral_large_gatherings, 0)
     + COALESCE(behavioral_outside_home, 0)
     + COALESCE(behavioral_touch_face, 0)) AS behavioral_index_raw,
    ((CASE WHEN behavioral_antiviral_meds IS NOT NULL THEN 1 ELSE 0 END)
     + (CASE WHEN behavioral_avoidance IS NOT NULL THEN 1 ELSE 0 END)
     + (CASE WHEN behavioral_face_mask IS NOT NULL THEN 1 ELSE 0 END)
     + (CASE WHEN behavioral_wash_hands IS NOT NULL THEN 1 ELSE 0 END)
     + (CASE WHEN behavioral_large_gatherings IS NOT NULL THEN 1 ELSE 0 END)
     + (CASE WHEN behavioral_outside_home IS NOT NULL THEN 1 ELSE 0 END)
     + (CASE WHEN behavioral_touch_face IS NOT NULL THEN 1 ELSE 0 END)) AS behavioral_answered_cnt,

    -- Demographics & Household (deliberate Unknown / Not Applicable buckets)
    age_group,
    COALESCE(NULLIF(TRIM(education), ''), 'Unknown / Not Reported') AS education,
    race,
    sex,
    COALESCE(NULLIF(TRIM(income_poverty), ''), 'Unknown / Not Reported') AS income_poverty,
    COALESCE(NULLIF(TRIM(marital_status), ''), 'Unknown / Not Reported') AS marital_status,
    COALESCE(NULLIF(TRIM(rent_or_own), ''), 'Unknown / Not Reported') AS rent_or_own,
    COALESCE(NULLIF(TRIM(employment_status), ''), 'Unknown / Not Reported') AS employment_status,
    hhs_geo_region,
    CASE TRIM(census_msa)
        WHEN 'MSA, Not Principle  City' THEN 'MSA, Not Principal City'
        WHEN 'MSA, Principle City' THEN 'MSA, Principal City'
        ELSE TRIM(census_msa)
    END AS census_msa,
    CAST(household_adults AS INTEGER) AS household_adults,
    CAST(household_children AS INTEGER) AS household_children,
    COALESCE(NULLIF(TRIM(employment_industry), ''), 'Unknown / Not Applicable') AS employment_industry,
    COALESCE(NULLIF(TRIM(employment_occupation), ''), 'Unknown / Not Applicable') AS employment_occupation,
    CASE WHEN employment_industry IS NULL OR TRIM(employment_industry) = '' THEN 1 ELSE 0 END AS employment_industry_missing,
    CASE WHEN employment_occupation IS NULL OR TRIM(employment_occupation) = '' THEN 1 ELSE 0 END AS employment_occupation_missing
FROM raw_flu_survey;

-- 3. Helpful indexes for fast analytical slicing
CREATE UNIQUE INDEX IF NOT EXISTS idx_clean_respondent_id ON fact_flu_survey_clean(respondent_id);
CREATE INDEX IF NOT EXISTS idx_clean_age_region ON fact_flu_survey_clean(age_group, hhs_geo_region);
CREATE INDEX IF NOT EXISTS idx_clean_doc_recc ON fact_flu_survey_clean(doctor_recc_h1n1, doctor_recc_seasonal);
CREATE INDEX IF NOT EXISTS idx_clean_insurance ON fact_flu_survey_clean(health_insurance_label);
