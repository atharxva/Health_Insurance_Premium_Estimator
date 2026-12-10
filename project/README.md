# Health Insurance Premium Estimator
Foundations of AI, ML & DS + ML Model Building · B.Tech CSE 2023-27 · Semester VII

## Deliverables → files
| Deliverable | File |
|---|---|
| EDA Notebook | `01_EDA.ipynb` |
| Feature Notebook | `02_Feature_Engineering.ipynb` |
| Model Notebook | `03_Modeling.ipynb` |
| Position Paper (2 pages) | `Position_Paper_Fair_Pricing.pdf` |
| Viva | `Viva_Notes.md` |

Supporting: `data/insurance.csv` (Kaggle *Medical Cost Personal Datasets*), `data/insurance_features.csv` (made by notebook 2), `figures/` (all plots), `results_*.csv` / `results.json` (tables).

## How to run
```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb 02_Feature_Engineering.ipynb 03_Modeling.ipynb
```
Run in order: notebook 2 writes `data/insurance_features.csv`, which notebook 3 reads. All use `random_state=42`. Notebooks are saved already executed.

## Objectives → where they are covered
| Objective | Where |
|---|---|
| Correlation vs causation (FDS-CO1) | NB1 §7 (region crude vs adjusted effect), paper §3 |
| EDA (FDS-CO3) | NB1 §2-5: histograms, scatter plots by smoker |
| Interaction features (MLB-CO1) | NB2: `smoker_bmi`, `smoker_obese`, BMI bands, 4-variant experiment |
| Regression models (MLB-CO2/3) | NB3 §2-4: Linear, Polynomial, Decision Tree, Gradient Boosting; RMSE/MAE/R² |
| Fairness (FDS-CO5) | NB3 §7 ablation + position paper |

## Key results (test set, 268 policies)
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear (raw features) | 5,087 | 3,593 | 0.82 |
| **Linear + smoker×BMI / bands (recommended)** | **3,377** | **2,014** | **0.92** |
| Polynomial (deg 2, ridge) | 3,911 | 2,600 | 0.89 |
| Decision Tree | 3,641 | 2,385 | 0.91 |
| Gradient Boosting | 3,370 | 2,065 | 0.92 |

* One feature (`smoker×BMI`) takes linear R² 0.82 → 0.89 and RMSE −23%.
* Baseline linear model under-prices obese smokers by ~$7,400 per policy on average.
* Dropping sex or region costs ~0 accuracy; dropping age costs +54% RMSE.
