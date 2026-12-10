import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Notebook 2 — Feature Engineering: Interaction & BMI-band features
**Goal (MLB-CO1):** create a **smoker × BMI interaction** and **BMI bands**, then show — with and without them — how a *linear* model changes.

Why: the EDA showed the effect of BMI depends on smoking status. A linear model `charges = b0 + b1·age + b2·bmi + b3·smoker + …` forces BMI to have the *same* slope for everyone.
""")
code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
sns.set_theme(style="whitegrid", palette="deep"); plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
RS = 42
df = pd.read_csv("data/insurance.csv").drop_duplicates().reset_index(drop=True)
df.shape
""")
md("## 1. Build the features")
code("""
f = pd.DataFrame({"age": df.age, "sex_male": (df.sex == "male").astype(int), "bmi": df.bmi,
                  "children": df.children, "smoker": (df.smoker == "yes").astype(int)})
f = pd.concat([f, pd.get_dummies(df.region, prefix="region", drop_first=True).astype(int)], axis=1)  # base = northeast

# --- Interaction features ---
f["smoker_bmi"]   = f.smoker * f.bmi                        # BMI slope differs for smokers
f["smoker_obese"] = f.smoker * (f.bmi >= 30).astype(int)    # jump for obese smokers

# --- BMI bands (WHO categories) ---
bands = pd.cut(df.bmi, bins=[0, 18.5, 25, 30, 100], right=False,
               labels=["underweight", "normal", "overweight", "obese"])
f["bmi_band"] = bands.astype(str)
band_dummies = pd.get_dummies(bands, prefix="bmi", dtype=int).drop(columns="bmi_normal")   # base = normal
f = pd.concat([f, band_dummies], axis=1)
f["charges"] = df.charges
print(f.bmi_band.value_counts()); f.head()
""")
md("""
| Feature | Meaning | Why |
|---|---|---|
| `smoker_bmi` | smoker (0/1) × BMI | lets the BMI slope be steeper for smokers |
| `smoker_obese` | smoker × (BMI ≥ 30) | captures the cost jump for obese smokers |
| `bmi_underweight / overweight / obese` | one-hot BMI bands (reference = normal) | non-linear BMI effect (a step at 30) |
""")
md("## 2. Visual check — does the interaction make sense?")
code("""
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
sns.boxplot(f.assign(group=np.where(f.smoker==1, "smoker", "non-smoker")), x="bmi_band", y="charges", hue="group",
            order=["underweight", "normal", "overweight", "obese"], ax=ax[0])
ax[0].set_title("Charges by BMI band × smoking status")
sns.scatterplot(f.assign(group=np.where(f.smoker==1, "smoker", "non-smoker")), x="smoker_bmi", y="charges", hue="group", alpha=.6, ax=ax[1])
ax[1].set_title("smoker_bmi vs charges (non-smokers collapse to 0)")
plt.savefig("figures/08_band_interaction.png"); plt.show()
""")
md("""
## 3. The experiment — same model, same split, with and without the interaction
Four **Linear Regression** variants on an identical 80/20 split (stratified by smoker) plus 5-fold CV on the training set:

* **A — Baseline:** age, sex, bmi, children, smoker, region
* **B — + interaction:** A + `smoker_bmi`
* **C — + bands only:** A + BMI-band dummies
* **D — + interaction + obese-smoker + bands**
""")
code("""
base = ["age", "sex_male", "bmi", "children", "smoker", "region_northwest", "region_southeast", "region_southwest"]
bandc = ["bmi_underweight", "bmi_overweight", "bmi_obese"]
sets = {"A  Baseline": base,
        "B  + smoker×BMI": base + ["smoker_bmi"],
        "C  + BMI bands": base + bandc,
        "D  + smoker×BMI + smoker×obese + bands": base + ["smoker_bmi", "smoker_obese"] + bandc}
tr, te = train_test_split(f, test_size=.2, random_state=RS, stratify=f.smoker)
rm = lambda y, p: np.sqrt(mean_squared_error(y, p))
rows, preds = [], {}
for name, cols in sets.items():
    m = LinearRegression().fit(tr[cols], tr.charges); p = m.predict(te[cols]); preds[name] = p
    cv = cross_validate(LinearRegression(), tr[cols], tr.charges, cv=5, scoring=("neg_root_mean_squared_error", "r2"))
    rows.append({"Model": name, "n_features": len(cols), "CV RMSE": -cv["test_neg_root_mean_squared_error"].mean(),
                 "Test RMSE": rm(te.charges, p), "Test MAE": mean_absolute_error(te.charges, p), "Test R²": r2_score(te.charges, p)})
res = pd.DataFrame(rows).set_index("Model"); res.round(3).to_csv("results_feature_experiment.csv")
res.round(3)
""")
code("""
a, b = res.iloc[0], res.iloc[1]
print(f"Adding ONE feature (smoker×BMI):  R² {a['Test R²']:.3f} → {b['Test R²']:.3f}   |   RMSE {a['Test RMSE']:,.0f} → {b['Test RMSE']:,.0f}  ({100*(b['Test RMSE']/a['Test RMSE']-1):+.1f}%)   |   MAE {a['Test MAE']:,.0f} → {b['Test MAE']:,.0f}")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), sharex=True, sharey=True)
for a_, (name, p) in zip(ax[[0, 1, 2]], [(k, preds[k]) for k in ["A  Baseline", "B  + smoker×BMI", "D  + smoker×BMI + smoker×obese + bands"]]):
    a_.scatter(te.charges, p, c=te.smoker, cmap="coolwarm", alpha=.65, s=22)
    a_.plot([0, 65000], [0, 65000], "k--", lw=1); a_.set_title(name + f"  (R²={r2_score(te.charges, p):.2f})")
    a_.set_xlabel("actual charges"); a_.set_ylabel("predicted charges")
plt.savefig("figures/09_actual_vs_predicted_linear.png"); plt.show()
""")
md("""
**Reading the plots:** red = smokers, blue = non-smokers. In the baseline, predictions for smokers are scattered far below/above the diagonal — the model can only apply *one* BMI slope. After adding `smoker_bmi` the red points collapse toward the diagonal.
""")
md("## 4. What did the interaction change? — the coefficients")
code("""
mA = LinearRegression().fit(tr[base], tr.charges)
mB = LinearRegression().fit(tr[sets["B  + smoker×BMI"]], tr.charges)
cA = dict(zip(base, mA.coef_)); cB = dict(zip(sets["B  + smoker×BMI"], mB.coef_))
print("Baseline  : one BMI slope for everyone                = $%.0f per BMI point" % cA["bmi"])
print("With int. : BMI slope for NON-smokers                 = $%.0f per BMI point" % cB["bmi"])
print("            BMI slope for SMOKERS (bmi + smoker_bmi)  = $%.0f per BMI point" % (cB["bmi"] + cB["smoker_bmi"]))
slopes = pd.DataFrame({"non-smoker": [cA['bmi'], cB['bmi']], "smoker": [cA['bmi'], cB['bmi'] + cB['smoker_bmi']]},
                      index=["A baseline", "B with interaction"]).round(0)
ax = slopes.plot.bar(rot=0, figsize=(6.5, 4)); ax.set_ylabel("$ per extra BMI point"); ax.set_title("BMI slope by smoking status")
plt.savefig("figures/10_bmi_slopes.png"); plt.show()
""")
md("""
**Plain-language explanation (for the viva / an actuary):**
> Without the interaction, the model says *"each extra BMI point adds about the same dollars for everybody"*. In reality, a non-smoker's bill barely moves with BMI, while a smoker's bill rises steeply with it. The interaction term gives smokers their **own BMI slope**, so the model stops averaging two very different groups together.
""")
code("""
f.drop(columns="bmi_band").to_csv("data/insurance_features.csv", index=False)
print("Saved data/insurance_features.csv", f.shape)
""")
md("""
## 5. Summary
* One engineered feature (`smoker_bmi`) lifts the linear model's test R² substantially and cuts RMSE/MAE materially (table above).
* BMI bands **alone** barely help (R² ≈ unchanged) — the band effect is not a global step, it only exists *for smokers*. Combined with the interaction and the obese-smoker flag (model D) they give the best linear model, because that is where the BMI-30 jump lives.
* The engineered dataset is saved and reused in **Notebook 3**.
""")
nb.cells = C
nbf.write(nb, "02_Feature_Engineering.ipynb")
