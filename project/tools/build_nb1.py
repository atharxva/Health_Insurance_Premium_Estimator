import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Notebook 1 — Exploratory Data Analysis
**Health Insurance Premium Estimator** · Foundations of AI, ML & DS + ML Model Building (Sem VII)

**Goal (FDS-CO3, FDS-CO1):** understand what drives medical `charges`, reveal the two-group structure created by smoking status, and discuss correlation vs causation for `region`.

**Dataset:** *Medical Cost Personal Datasets* (`insurance.csv`, Kaggle) — 1,338 people; columns: `age, sex, bmi, children, smoker, region, charges`.
""")
code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LinearRegression
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
df = pd.read_csv("data/insurance.csv")
print(df.shape); df.head()
""")
md("## 1. Data quality")
code("""
print(df.dtypes, "\\n")
print("Missing values per column:\\n", df.isna().sum(), "\\n")
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after dropping duplicates:", df.shape)
df.describe().round(2)
""")
md("""
No missing values. One exact duplicate row is dropped (it would otherwise leak between train and test later).
""")
md("## 2. Distribution of the target (`charges`) — the two-group structure")
code("""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
sns.histplot(df, x="charges", bins=40, ax=ax[0], color="grey")
ax[0].set_title("Charges — all policyholders (right-skewed)")
sns.histplot(df, x="charges", hue="smoker", bins=40, ax=ax[1], multiple="layer", alpha=.6)
ax[1].set_title("Charges split by smoking status")
sns.histplot(df.assign(log_charges=np.log(df.charges)), x="log_charges", hue="smoker", bins=40, ax=ax[2], alpha=.6)
ax[2].set_title("log(Charges) split by smoking status")
plt.savefig("figures/01_charges_distribution.png"); plt.show()
print(df.groupby("smoker").charges.agg(["count", "mean", "median", "std"]).round(0))
""")
md("""
**Takeaway:** the overall histogram looks like one skewed lump with a hump on the right. Splitting by `smoker` shows why — it is really **two populations**: non-smokers concentrated at low charges, and smokers shifted far to the right with a much wider spread. A single global model must straddle both.
""")
md("## 3. Other univariate distributions")
code("""
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
sns.histplot(df, x="age", bins=25, ax=ax[0]); ax[0].set_title("Age")
sns.histplot(df, x="bmi", bins=30, kde=True, ax=ax[1]); ax[1].set_title("BMI")
sns.countplot(df, x="children", ax=ax[2]); ax[2].set_title("Children")
sns.countplot(df, x="region", hue="smoker", ax=ax[3]); ax[3].set_title("Region × smoker")
plt.tight_layout(); plt.savefig("figures/02_other_distributions.png"); plt.show()
print("Smokers: %.1f%% of policyholders" % (100*(df.smoker=="yes").mean()))
""")
md("## 4. Scatter plots — where the groups separate")
code("""
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
sns.scatterplot(df, x="bmi", y="charges", hue="smoker", alpha=.7, ax=ax[0])
ax[0].axvline(30, color="k", ls="--", lw=1); ax[0].text(30.3, df.charges.max()*.97, "BMI = 30 (obese)", fontsize=9)
ax[0].set_title("Charges vs BMI — smokers split at BMI ≈ 30")
sns.scatterplot(df, x="age", y="charges", hue="smoker", alpha=.7, ax=ax[1])
ax[1].set_title("Charges vs Age — three visible 'bands'")
plt.savefig("figures/03_scatter_bmi_age.png"); plt.show()
""")
md("""
**Takeaways**
* **Non-smokers (blue):** charges rise smoothly and slowly with BMI; age creates an upward ‘ramp’.
* **Smokers (orange):** BMI < 30 smokers sit in a mid-cost cloud; **smokers with BMI ≥ 30 jump to a much higher cost level**. This is a *smoker × BMI interaction* — the BMI effect is **not the same** for smokers and non-smokers.
* In the age plot you can see roughly three parallel bands (non-smokers, smokers, and high-BMI smokers), all rising with age.
""")
code("""
df["bmi_obese"] = np.where(df.bmi >= 30, "BMI ≥ 30", "BMI < 30")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for s, c in [("no", "C0"), ("yes", "C1")]:
    sub = df[df.smoker == s]
    sns.regplot(sub, x="bmi", y="charges", scatter_kws={"alpha": .25}, color=c, ax=ax[0], label=f"smoker={s}")
ax[0].legend(); ax[0].set_title("Separate BMI slopes for smokers vs non-smokers")
pivot = df.pivot_table(index="smoker", columns="bmi_obese", values="charges", aggfunc="mean").round(0)
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax[1]); ax[1].set_title("Mean charges: smoker × BMI group")
plt.tight_layout(); plt.savefig("figures/04_interaction_evidence.png"); plt.show()
print(pivot)
""")
md("""
The heat-map is the key evidence. Compare the *jump from BMI<30 to BMI≥30* inside each row: it is small for non-smokers and very large for smokers. If effects were simply additive, the two differences would be about equal.
""")
md("## 5. Charges by categorical variables")
code("""
fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), sharey=True)
for a, col in zip(ax, ["smoker", "sex", "region", "children"]):
    sns.boxplot(df, x=col, y="charges", ax=a); a.set_title(f"Charges by {col}")
plt.tight_layout(); plt.savefig("figures/05_boxplots_categorical.png"); plt.show()
""")
md("""
`smoker` clearly separates the distributions; `sex`, `region` and `children` show only small differences in the median (though note how many high outliers belong to smokers).
""")
md("## 6. Correlation")
code("""
num = df.assign(smoker_bin=(df.smoker=="yes").astype(int), sex_male=(df.sex=="male").astype(int))[
    ["age", "bmi", "children", "smoker_bin", "sex_male", "charges"]]
plt.figure(figsize=(6.5, 5)); sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix"); plt.savefig("figures/06_correlation.png"); plt.show()
""")
md("""
`smoker` has by far the strongest correlation with `charges` (~0.79); `age` is next (~0.30); `bmi` is weakly correlated **overall** (~0.20) — because its effect is concentrated among smokers. A correlation matrix is a *linear, additive* summary and cannot see the interaction.
""")
md("""
## 7. Correlation vs Causation — does *region* "cause" higher charges? (FDS-CO1)

Raw averages by region differ a little. Does living in the Southeast *cause* higher bills? Let's test whether region still matters after we account for **who lives there**.
""")
code("""
reg = df.groupby("region").agg(mean_charges=("charges", "mean"), mean_age=("age", "mean"),
                               mean_bmi=("bmi", "mean"), smoker_rate=("smoker", lambda s: (s=="yes").mean()))
print(reg.round(2).sort_values("mean_charges", ascending=False))

# Region effect: crude vs adjusted (OLS via sklearn)
X_reg = pd.get_dummies(df.region, drop_first=True).astype(float)
crude = LinearRegression().fit(X_reg, df.charges)
Z = pd.concat([X_reg, df[["age", "bmi", "children"]],
               (df.smoker=="yes").astype(float).rename("smoker"), (df.sex=="male").astype(float).rename("male")], axis=1)
adj = LinearRegression().fit(Z, df.charges)
out = pd.DataFrame({"crude (region only)": crude.coef_, "adjusted (+age,bmi,kids,smoker,sex)": adj.coef_[:X_reg.shape[1]]},
                   index=X_reg.columns).round(0)
print("\\nRegion coefficients vs reference region 'northeast' (USD):"); out
""")
code("""
fig, ax = plt.subplots(figsize=(7, 4)); out.plot.bar(ax=ax); ax.axhline(0, c="k", lw=.8)
ax.set_title("Southeast 'premium' disappears once we control for who lives there"); ax.set_ylabel("USD vs northeast")
plt.xticks(rotation=0); plt.savefig("figures/07_region_crude_vs_adjusted.png"); plt.show()
""")
md("""
### Discussion
* **Correlation:** region *is* correlated with charges — e.g. the Southeast has the highest average bill.
* **But the regions differ in composition:** the Southeast has a higher smoker rate and higher mean BMI (table above). Those are strong cost drivers, so part of the "region effect" is **confounding** — region is a *proxy* for the mix of smokers/BMI, not a cause in itself. After adjusting, the Southeast's apparent premium (about +$1,300) **flips into a discount (about −$1,000)**, and the other two regions change only modestly (see chart). The raw Southeast gap was driven by who lives there, not by the place itself.
* **Possible real causal channels** that this dataset cannot observe: local hospital prices, provider density, climate/lifestyle, income, access to preventive care. Region may be a *marker* for these, not the mechanism.
* **Why it matters:** an observational dataset with no experiment/intervention supports **prediction**, not causal claims. Charging more because of region would price a *proxy*, not a cause — this feeds directly into the fairness debate in the position paper.
""")
md("""
## 8. EDA summary — what we carry forward
1. `charges` is right-skewed and **bimodal by smoking status** → smoking is the dominant factor.
2. The effect of BMI depends on smoking (BMI ≥ 30 smokers are far costlier) → create **smoker × BMI** and **BMI-band** features (Notebook 2).
3. Age acts as a steady upward ramp for all groups.
4. `sex`, `region`, `children` have small marginal effects; region's effect is largely confounded.
5. A purely additive linear model will under-price smokers with high BMI → test this in Notebook 3 via residual analysis.
""")
nb.cells = C
nbf.write(nb, "01_EDA.ipynb")
