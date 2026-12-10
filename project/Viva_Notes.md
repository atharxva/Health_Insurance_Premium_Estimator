# Viva — explaining the interaction effect to an actuary

## 30-second answer
"Smoking raises costs, and high BMI raises costs, but together they raise costs far more than the two effects added up. A plain linear model gives BMI one slope for everyone — about $331 per BMI point. The truth is about $17 per point for non-smokers and about $1,519 per point for smokers. Adding a smoker×BMI term lets smokers have their own BMI slope. That single feature raised test R² from 0.82 to 0.89 and cut RMSE by 23%."

## Say it in actuarial language
* The risk factors are **not multiplicative-additive on the same scale**; the BMI relativity depends on smoker status (an interaction / effect modification).
* Without the term the model **under-prices obese smokers** (≈ +$7,400 average shortfall) and **over-prices non-obese smokers** ($8–11k) — cross-subsidy and adverse-selection risk.

## Likely questions
1. **Why not just use Gradient Boosting?** It ties the linear+interaction model (RMSE 3,370 vs 3,377). The linear one is transparent and easier to defend to a regulator; GB is the challenger.
2. **How did you avoid over-fitting?** One stratified split, tuning only by 5-fold CV on train, test touched once; GB/tree depth limited.
3. **Why is test RMSE lower than train RMSE?** This 268-row split is slightly easier; I rely on CV RMSE for ranking (linear+interaction 4,685 vs GB 4,750).
4. **Does region cause higher charges?** No evidence. Southeast looks +$1,300 raw but −$1,000 after controlling for smoking/BMI/age: confounding by population mix.
5. **Which factors should be allowed?** Age (capped), smoking/BMI (with safeguards). Not sex or region — they add ~0 accuracy.
6. **Why did polynomial regression do OK?** Degree 2 includes smoker×bmi automatically, but adds many other terms that mostly add noise.
7. **Limitations?** Small single-year US dataset, no health history or income, tiny group cells (2–14 test policies), no causal identification.
8. **Residual convention?** actual − predicted; positive = under-priced.
