# Health Insurance Premium Estimator

Foundations of AI, ML & DS + ML Model Building · B.Tech CSE 2023-27 · Semester VII

## Repository Structure

```
.
├── Position_Paper_Fair_Pricing.pdf   # 2-page position paper on fair pricing
└── project/
    ├── 01_EDA.ipynb                  # Exploratory Data Analysis (FDS-CO1, FDS-CO3)
    ├── 02_Feature_Engineering.ipynb  # Interaction features & 4-variant experiment (MLB-CO1)
    ├── 03_Modeling.ipynb             # Regression models & fairness ablation (MLB-CO2/3, FDS-CO5)
    ├── Position_Paper_Fair_Pricing.pdf
    ├── Viva_Notes.md
    ├── data/                         # insurance.csv & insurance_features.csv
    ├── figures/                      # Generated plots
    ├── tools/                        # Helper scripts
    └── requirements.txt
```

## Quick Start

```bash
cd project
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb 02_Feature_Engineering.ipynb 03_Modeling.ipynb
```

Run the notebooks in order: `02_Feature_Engineering.ipynb` generates `data/insurance_features.csv`, which `03_Modeling.ipynb` reads. All experiments use `random_state=42`.

## Key Results (Test Set, 268 Policies)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear (raw features) | 5,087 | 3,593 | 0.82 |
| **Linear + smoker×BMI / bands (recommended)** | **3,377** | **2,014** | **0.92** |
| Polynomial (deg 2, ridge) | 3,911 | 2,600 | 0.89 |
| Decision Tree | 3,641 | 2,385 | 0.91 |
| Gradient Boosting | 3,370 | 2,065 | 0.92 |

- Adding `smoker×BMI` improves linear R² from 0.82 to 0.89 and reduces RMSE by 23%.
- The baseline linear model under-prices obese smokers by ~$7,400 per policy on average.
- Dropping `sex` or `region` has ~0 impact on accuracy; dropping `age` increases RMSE by +54%.

See [`project/README.md`](project/README.md) for full deliverable and objective mappings.
