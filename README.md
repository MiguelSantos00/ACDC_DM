# ACDC_DM

**Data Mining project 2026/27, NOVA IMS** · **Group 55:** Afonso Domingos (20260679), Mariana Silva (20260582), Miguel Santos (20260513)

ACDC is a coworking company. This project segments its 15,046 members by their value and by how they use the space, to support marketing and retention. The work follows CRISP-DM and is split into deliveries.

---

## Deliveries

| Delivery | Date | Points | What it covers | Details |
|---|---|---|---|---|
| 1. Exploratory Data Analysis | 4 November 2026 | 20 | Understanding and cleaning the data, new features, dashboard | [Delivery1_EDA](Delivery1_EDA/README.md) |
| 2. Clustering | 3 January 2027 | 60 | Imputation, clustering, final segments, marketing actions | [Delivery2_Clustering](Delivery2_Clustering/README.md) |
| 3. Discussion | January 2027 | 20 | Discussion of the project with the teachers | |

---

## Repository

| Path | What it is |
|---|---|
| `DM2627_ProjectGuidelines.pdf` | Project guidelines |
| `fall2627_env.yml` | Python environment, used by both notebooks |
| `data/raw/` | Original dataset, never modified |
| `data/clean/` | Datasets created by the notebooks. They are not in the repository, only the saved UMAP maps are |
| `Delivery1_EDA/` | Notebook, slides, dashboard and helper functions of Delivery 1 |
| `Delivery2_Clustering/` | Notebook, helper functions and figures of Delivery 2 |

---

## How to run

1. Create the environment, from the repository root:

   ```
   conda env create -f fall2627_env.yml
   conda activate Fall2627
   ```

2. Run `Delivery1_EDA/Group55_EDA_Code.ipynb` from top to bottom. It creates the clean dataset.
3. Run `Delivery2_Clustering/Group55_Clustering_Code.ipynb` from top to bottom. It creates the dataset with the segments.

Keep the folders as they are, since Delivery 2 uses the clean dataset, the chart functions and the logo of Delivery 1.
