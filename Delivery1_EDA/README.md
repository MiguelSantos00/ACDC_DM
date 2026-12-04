# Delivery 1: Exploratory Data Analysis

**Group 55** · Afonso Domingos (20260679), Mariana Silva (20260582), Miguel Santos (20260513)
**Delivered:** 4 November 2026 · **Weight:** 20 points (notebook 5, slides 15)

The first phase of the ACDC member segmentation project. We explored the membership and space-usage data, cleaned it, built new features for the clustering, and saved a clean dataset for Delivery 2. The work follows CRISP-DM: Business Understanding, Data Understanding and Data Preparation.

---

## Files

| File | What it is |
|---|---|
| `Group55_EDA_Code.ipynb` | The notebook with the whole analysis, executed with all outputs |
| `Group55_EDA_Slides.pdf` | Discussion slides: 5 slides of content plus the cover |
| `Group55_EDA_Dashboard.pbix` | Interactive Power BI dashboard (bonus component) |
| `Group55_EDA_Dashboard.pdf` | The four dashboard pages exported as PDF |
| `cleaning.py` | Helper functions: category spelling and the IQR outlier summary |
| `charts.py` | Chart functions, project colours, plan order and the list of add-on columns |
| `LogoCab.png` | Logo used in the notebook header |

## How to run

1. Create the environment from `fall2627_env.yml`, in the repository root.
2. Put the original file in `data/raw/acdc_dataset.csv`. It is never modified.
3. Run `Group55_EDA_Code.ipynb` from top to bottom, from this folder.

The notebook writes the clean dataset to `data/clean/acdc_dataset_clean.csv`. That folder is in `.gitignore`, so run the notebook once before starting Delivery 2.

---

## Notebook structure

| Section | What happens |
|---|---|
| **1. Business Understanding** | ACDC's goal: segment members by value and by usage behaviour, to support marketing and retention |
| **2. Data Understanding** | Load the data (2.1) and the metadata (2.2). First look (2.3). Data quality: types, describe, unique values, value counts, duplicates (2.4). Format standardisation (2.5). Histograms of the raw data to find problems (2.6) |
| **3. Data Cleaning** | Status and tenure (3.1), placeholders and impossible values (3.2), inconsistent dates (3.3), wrong units (3.4), negative values (3.5), service flags (3.6), outliers (3.7), summary (3.8) |
| **4. Exploratory Data Analysis** | On the clean data: univariate analysis (4.1), bivariate analysis by plan, usage, active vs ended and correlation (4.2), members over time (4.3), implications for the segmentation (4.4) |
| **5. Feature Engineering** | Nine new features (5.1–5.9), then their distributions (5.10), differences by plan (5.11), redundancy check (5.12) and value vs engagement (5.13) |
| **6. Export the Clean Data** | Save the clean dataset for Delivery 2 |
| **7. Conclusions** | Findings, expected segments, data quality and the plan for Delivery 2 |

---

## Data cleaning

From **15,465** rows to **15,046** members: 182 duplicates and 237 inconsistent records removed (419 rows in total, 2.7%).

| Problem | What we did |
|---|---|
| 182 duplicate rows (15 repeated IDs, 167 identical members with a different ID) | Removed |
| Two date formats; categories with many spellings (12 for gender, 43 for industry); `lifetime_value` stored as text | Standardised |
| End date `1970-01-01` (3,912 members) | Marked as active (`is_active`), end date left empty |
| Placeholders: `999` days since last visit, −1 colleagues, "unknown" industry | Set to missing |
| Impossible values: ages below 18 or above 100, more than 7 visits a week, zero lifetime values | Set to missing |
| Invalid plan days (0 or 9) | Filled from the plan tier, and the 37 entitled visits derived from them recalculated |
| Memberships ending before they start (149), swipes after the end (61) or after the extraction date (27) | Removed |
| 77 lifetime values in cents, 19 meeting-room values in minutes | Converted to euros and hours |
| Negative service amounts | Made positive (all were flagged users) |
| Negative lifetime values, visits and renewals; visits above the plan maximum | Set to missing |
| 253 service flags that contradicted the recorded amounts | Rebuilt from the amounts |
| 5 lifetime values above 3,000 € per month | Set to missing |
| Multivariate outliers (Isolation Forest and LOF) | Flagged, not removed |

**No values were imputed.** That is the first step of Delivery 2. The main missing values left in the clean data are:

| Variable | Missing |
|---|---|
| `lifetime_value` | 18.5% |
| `meeting_room_hours`, `days_since_last_visit` | 8.4% each |
| `guest_passes_issued` | 8.2% |
| `age`, `industry` | 4.5% each |
| `n_colleagues_on_account` | 3.7% |
| `gender`, `country` | 3.4% and 2.7% |
| `plan_tier`, `n_renewals`, `total_visits`, `avg_weekly_visits` | Under 1% each |

---

## Main findings

- **Retention is ACDC's main problem.** Only 26% of members are still active and half never renewed. The member base peaked at about 6,900 in September 2022 and fell to about 4,000 by the end of 2023.
- **Value grows with the plan.** The median lifetime value goes from about 350 € on hot desk to about 21,000 € on private office, because premium members pay more per month and stay much longer.
- **Value and usage are separate dimensions.** The plan sets the monthly value, but usage ranges from almost never to every day inside every plan. Private office members pay the most and use only about 15% of their days.
- **The members who stay are the ones who come least.** Active members use a median of 23% of their plan, against 57% for those who left. One in three active members hasn't visited in more than 90 days.
- **Add-ons differ by plan.** Mail handling and phone booths on private office, storage on dedicated desk, day passes on hot desk and flex. One in five members uses no add-on.
- **Profile variables barely matter.** Age, gender and team accounts hardly change the plan mix; industry matters a little.

**Expected segments:** four or five, to be tested in Delivery 2:
- short-term occasional users on the cheaper plans
- regulars who use most of their plan
- loyal high-value dedicated desk members
- premium accounts used as a business address
- active members who have stopped coming

---

## Engineered features

| Feature | Formula | Use |
|---|---|---|
| `membership_duration_months` | `tenure_days` / 30.44 | Length of stay; replaces `tenure_days` |
| `revenue_per_month` | lifetime value ÷ months (from 1 month) | Value per month, separated from length of stay |
| `renewals_per_year` | renewals ÷ years | Loyalty rate. 160 values above 12 need checking |
| `plan_tier_level` | plan as 1 to 5 | Sorting, dashboards and correlations; not a clustering input |
| `utilisation_rate` | actual ÷ entitled visits | Usage on a 0–1 scale, comparable across plans |
| `total_addons_used` | number of add-ons used | Breadth of service use; the only genuinely new information |
| `service_hours_per_month` | (meeting-room + event hours) ÷ months | Use of bookable spaces |
| `guest_passes_per_month` | guest passes ÷ months | Client-facing use |
| `total_account_members` | colleagues + 1 | Describes the clusters |

Most per-month features rank members like their original totals (ρ from 0.93 to 1), so they should replace them in the clustering, not be added to them.

---

## Bonus components

1. **Multidimensional outlier detection** (notebook section 3.7.2). Isolation Forest and LOF each flag about 300 members, with only 1 in common:
   - Isolation Forest finds the most engaged, high-value members (long stays, heavy service use, half on private office).
   - LOF finds short, low-value memberships with unusual combinations.
   - Both groups are kept and saved as the flags `outlier_iforest` and `outlier_lof`.
2. **Interactive EDA dashboard** (`Group55_EDA_Dashboard.pbix`). Four Power BI pages, with filters:
   - overview and retention
   - value by plan
   - usage behaviour and at-risk members
   - add-on services

---

## Handover to Delivery 2

The clean dataset has **15,046 members and 43 columns**: the original variables, `is_active`, `tenure_days`, the two outlier flags and the nine engineered features. Delivery 2 starts from it with:

1. **Imputation.** Some values can be recovered exactly from linked variables:
   - 0 colleagues for individual accounts
   - the plan from the plan days (2, 3 and 7 days)
   - days since the last visit from the dates
   - total visits from weekly visits × weeks

   The rest can be estimated within each plan, since value and usage depend strongly on it. After imputing, the engineered features must be recomputed.
2. **Preparation.**
   - Log-transform the skewed service variables.
   - Keep one variable from each redundant pair: `utilisation_rate` instead of `avg_weekly_visits` and `actual_visits_last_period`, the per-month features instead of the totals, and `membership_duration_months` instead of `tenure_days`.
   - Scale the variables and encode the categorical ones.
3. **Segmentation.** Cluster value and behaviour separately. Use `is_active` and the profile variables (age, industry, team size) to describe the clusters, not to build them.
