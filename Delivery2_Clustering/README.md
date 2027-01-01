# Delivery 2: Clustering Analysis

**Group 55** · Afonso Domingos (20260679), Mariana Silva (20260582), Miguel Santos (20260513)
**Due:** 3 January 2027 · **Weight:** 60 points (notebook 5, report 55)

The second phase of the ACDC member segmentation project. We filled the missing values, clustered the members by value and by behaviour, merged the two results into six final segments, and gave each segment a marketing action. The work follows CRISP-DM: the end of Data Preparation, Modelling, Evaluation and Deployment.

---

## Files

| File | What it is |
|---|---|
| `Group55_Clustering_Code.ipynb` | The notebook with the whole analysis, executed with all outputs |
| `clustering.py` | Functions and shared settings the notebook imports: imputation methods, clustering tests, charts and animations |
| `figures/animations/` | Animations of the notebook (GIF) with a static version of each one (PNG): K-Means converging, the outliers joining the segments, and the effect of the fuzzifier |

The notebook also uses these files from the rest of the repository:

| File | Used for |
|---|---|
| `data/clean/acdc_dataset_clean.csv` | The clean dataset, created by the Delivery 1 notebook |
| `data/clean/umap_coordinates.npz` | Saved UMAP maps, so that every computer draws the same ones |
| `Delivery1_EDA/charts.py` | Project colours, plan order and chart functions |
| `Delivery1_EDA/LogoCab.png` | Logo used in the notebook header |

## How to run

1. Create the environment from `fall2627_env.yml`, in the repository root.
2. Run `Delivery1_EDA/Group55_EDA_Code.ipynb` once. It creates the clean dataset, which is not in the repository.
3. Run `Group55_Clustering_Code.ipynb` from top to bottom, from this folder. It takes about 20 minutes.

The notebook writes the members with their segments to `data/clean/acdc_dataset_segments.csv`.

---

## Notebook structure

| Section | What happens |
|---|---|
| **1. Load the Clean Data** | The clean dataset of Delivery 1 |
| **2. Imputation** | Exact recovery from linked variables (2.3), test of five estimation methods (2.4), estimates (2.5), engineered features calculated again (2.6), check (2.7) |
| **3. Preparation for Clustering** | Features of each perspective (3.1), cap and log (3.2), scaling (3.3) |
| **4. Modelling** | Value (4.1) and behaviour (4.2), with the same steps: six methods, choice of the number of clusters, stability and profile |
| **5. Evaluation** | Comparison of the methods (5.1), merge into the final segments, decision tree and maps (5.2), profiles and marketing actions (5.3) |
| **6. Export the Segments** | Save the members with their segments |
| **7. Bonus** | Fuzzy C-Means (7.1) and financial impact (7.2) |
| **8. Conclusions** | Answers to the main questions, limitations and future work |

---

## How the segments were built

1. **Imputation.** 3,696 values were recovered exactly from linked variables. The rest was estimated from the 5 most similar members (KNN), and unknown genders, industries and countries got their own category.
2. **Features.** Three for value (`revenue_per_month`, `membership_duration_months`, `renewals_per_year`) and five for behaviour (`utilisation_rate`, `days_since_last_visit`, `service_hours_per_month`, `guest_passes_per_month`, `total_addons_used`).
3. **Outliers.** The 301 members flagged by the Isolation Forest were left out of the fit and assigned to the nearest cluster afterwards.
4. **Clusters.** K-Means with 4 clusters in each perspective. It was compared with hierarchical clustering, SOM, Gaussian Mixture, DBSCAN and Mean Shift, had the highest R² (0.70 on value and 0.66 on behaviour), and was the only method tested with several seeds that was stable in both perspectives.
5. **Merge.** The 16 combinations of the two results were merged with ward into 6 final segments, which explain 63% of the variance of the eight features.

---

## Final segments

| Segment | Members | Still active | Main traits | Marketing action | ROI in 12 months |
|---|---|---|---|---|---|
| Short-term disengaged | 4,635 (31%) | 11% | Short memberships on the cheaper plans, never renew | Welcome programme for the first weeks | 66% |
| Frequent non-renewers | 2,136 (14%) | 22% | Use 84% of their plan, but only 16% ever renewed | Renewal offer with a one-off benefit | 178% |
| Loyal desk regulars | 3,059 (20%) | 15% | Renew about once a year and use 81% of their plan, but few services | Upsell to more days or meeting room hours | 311% |
| Loyal absentees | 1,854 (12%) | 88% | Longest memberships, use only 5% of their plan | Account review for the private office group; no win-back for the others for now | 354% (review), -74% (win-back) |
| Premium service users | 1,951 (13%) | 26% | Pay 412 € per month, book rooms, bring almost no guests | Loyalty benefit tied to the renewal | 123% |
| High-value hosts | 1,411 (9%) | 20% | Pay the most (447 € per month), book rooms and bring guests | Hosting offers, such as guest pass bundles | 253% |

The ROI uses assumed costs and effects, not ACDC data (notebook section 7.2.3).

---

## Main findings

- **The loyal absentees matter most.** They are 42% of the active members and bring 44.5% of the monthly revenue, but they hardly come. They also leave the least.
- **The segments come from how members pay and use the space, not from who they are.** The plan and the membership status differ clearly between them. Age, gender and team accounts do not.
- **The cheap actions return the most.** All the actions together cost 91k € and bring 163k € of extra revenue in 12 months, with the assumed effects.

## Limitations

- **The merge is the least stable step.** With other seeds the six segments are always the same. On random samples with 80% of the members, they stay in 32 of 50 tries.
- **Some values are estimates.** Between 18% and 32% of the members of each segment have at least one.
- **The financial figures are revenue, not profit,** and depend on the assumed effects.

---

## Bonus components

1. **Fuzzy C-Means** (notebook section 7.1). Gives every member a degree of membership in each segment. It puts 90% of the members in the same segment as the final solution and shows who sits between two segments.
2. **Financial impact** (notebook section 7.2). Current value of each segment, customer lifetime value over 36 months, return of each marketing action, and how it changes with the assumptions.
