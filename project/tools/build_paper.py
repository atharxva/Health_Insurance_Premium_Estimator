from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm

ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["Normal"], fontName="Times-Roman", fontSize=10, leading=12.6, spaceAfter=4.5, alignment=4)
H = ParagraphStyle("H", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#1F3A5F"))
T = ParagraphStyle("T", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=15, leading=18, spaceAfter=2)
S = ParagraphStyle("S", parent=ss["Normal"], fontName="Helvetica-Oblique", fontSize=9, alignment=1, spaceAfter=6, textColor=colors.grey)
SM = ParagraphStyle("SM", parent=B, fontSize=8.3, leading=10, alignment=0, textColor=colors.HexColor("#333333"))
bul = lambda t: Paragraph("&bull; " + t, ParagraphStyle("bl", parent=B, leftIndent=12, firstLineIndent=-8, spaceAfter=2.5))

doc = SimpleDocTemplate("Position_Paper_Fair_Pricing.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.6*cm, bottomMargin=1.5*cm,
                        title="Position Paper: Which Factors Are Fair to Use in Health-Insurance Pricing?", author="B.Tech CSE (2023-27), Sem VII")
s = []
s += [Paragraph("Which Factors Are Fair to Use in Health-Insurance Pricing?", T),
      Paragraph("Position paper &middot; Health Insurance Premium Estimator &middot; FDS-CO5 (and FDS-CO1)", S)]

s += [Paragraph("1. The question and my position", H),
 Paragraph("A pricing model that predicts well is not automatically a model that is fair to use. Using the <i>Medical Cost Personal Datasets</i> "
  "(1,337 policyholders after removing one duplicate), I built models that predict annual medical charges and then asked: should <b>age, sex and region</b> be allowed as pricing factors? "
  "<b>My position:</b> (i) <b>age should be allowed, within a regulated band cap</b>; (ii) <b>sex should not be used</b>; (iii) <b>region should not be used as a free-standing rating factor</b>, "
  "and if geography is needed it should be limited to cost-based, regulator-approved rating areas. "
  "Smoking and BMI are more defensible because they are health-related and, to a degree, modifiable, but they too need safeguards (Section 5).", B)]

s += [Paragraph("2. What the data say", H),
 Paragraph("Smoking dominates the cost structure: mean charges are about $32,050 for smokers versus $8,441 for non-smokers. The effect of BMI is not additive: a plain linear model implies about "
  "$331 per BMI point for everyone, but once a smoker&times;BMI interaction is added the slope is about <b>$17</b> for non-smokers and <b>$1,519</b> for smokers. "
  "That one feature lifts the linear model's test R<super>2</super> from 0.82 to 0.89 and cuts RMSE by 23%; with the obese-smoker flag and BMI bands R<super>2</super> reaches 0.92. "
  "The raw linear model systematically <b>under-prices obese smokers</b> (average shortfall about $7,400 per policy) and over-prices smokers with BMI below 30 by $8,000 to $11,000. "
  "I then re-fitted the tuned Gradient Boosting model with each factor removed:", B)]

data = [["Factors available to the model", "Test RMSE ($)", "Test R<super>2</super>", "RMSE change"],
        ["All (age, sex, region, BMI, smoker, children)", "3,370", "0.92", "&mdash;"],
        ["Drop sex", "3,367", "0.92", "-0.1%"],
        ["Drop region", "3,346", "0.92", "-0.7%"],
        ["Drop sex + region", "3,337", "0.92", "-1.0%"],
        ["Drop age", "5,197", "0.81", "+54%"],
        ["Drop age + sex + region", "5,212", "0.81", "+55%"]]
data = [[Paragraph(c, ParagraphStyle("c", parent=B, fontSize=8.8, leading=10.5, alignment=0 if i == 0 else 1, spaceAfter=0)) for i, c in enumerate(r)] for r in data]
t = Table(data, colWidths=[7.8*cm, 3*cm, 2.4*cm, 3.2*cm])
t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")), ("GRID", (0, 0), (-1, -1), .4, colors.grey),
                       ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
s += [t, Paragraph("Table 1. Cost of excluding a factor (Gradient Boosting, same 80/20 split; test set of 268 policies, so differences below about 1% are noise).", SM), Spacer(1, 3)]
s += [Paragraph("Dropping sex or region costs <b>no measurable accuracy</b> once smoking, BMI and age are known; dropping age costs more than half again in error. "
  "Permutation importance agrees: shuffling smoking, BMI or age raises test RMSE by about $11,200, $3,700 and $3,100, while shuffling sex or any region changes it by essentially $0.", B)]

s += [Paragraph("3. Correlation is not causation: why region is a weak basis for pricing", H),
 Paragraph("Raw averages make the Southeast look expensive (about +$1,300 versus the Northeast). But the Southeast has more smokers (25% vs 21%) and a higher mean BMI (33.4 vs 29.2). "
  "After controlling for age, BMI, children, smoking and sex, the Southeast &ldquo;premium&rdquo; <b>flips to about &minus;$1,000</b>. Region is therefore a <i>proxy</i> for the mix of people living there, "
  "not a cause of higher costs. Real causal channels (local hospital prices, provider density, income, access to care) are not in the data, and an observational dataset cannot separate them. "
  "Charging someone more because of where they live would price a stereotype of their neighbours rather than their own risk, and region can also stand in for socio-economic status or ethnicity.", B)]

s += [Paragraph("4. Factor-by-factor argument", H),
 bul("<b>Age &mdash; allow, with limits.</b> It is the strongest legitimate predictor after smoking (accuracy collapses without it), it is objective, and every policyholder passes through every age. "
     "Its fairness cost is affordability for older people, so it should be capped (the US ACA, for example, limits the oldest-to-youngest ratio to 3:1) and ideally paired with community or risk-pooling mechanisms."),
 bul("<b>Sex &mdash; do not use.</b> The data show no accuracy benefit, so the actuarial case for it is empty; what remains is a protected characteristic that people do not choose, and the linear model's small male discount (about $540) "
     "would only entrench a group-based price. The ACA already bans sex rating, and EU rules since 2012 prohibit it in insurance pricing."),
 bul("<b>Region &mdash; do not use as a free-standing factor.</b> No accuracy gain, and it is a confounded proxy (Section 3) with proxy-discrimination risk. If cost differences are genuinely driven by local prices, use regulator-approved rating areas tied to measured provider costs, not raw geography."),
 bul("<b>Smoking and BMI &mdash; allow, with safeguards.</b> They carry most of the predictive power and are partly modifiable, which supports a <i>responsibility</i> argument. But they are also correlated with income and health conditions, "
     "BMI is a crude measure, and a smoker&times;BMI price can become punitive; I would cap the surcharge (the ACA caps tobacco at 1.5:1) and offer cessation programmes.")]

s += [Paragraph("5. Counter-arguments and limits of this study", H),
 Paragraph("<b>Against my view:</b> an insurer may say that accurate risk-based pricing is itself fair, that banning a factor invites adverse selection, and that removing sex or region costs nothing here only because "
  "the other variables carry the signal. My answer: where a factor adds no predictive value there is nothing to defend; where it does (age) I accept it with a cap. "
  "<b>Limitations:</b> one small, single-country, single-year dataset; no medical history, income or ethnicity, so I could not test <i>proxy discrimination</i> directly; small test groups (some cells have only 2 to 14 policies); "
  "and the data cannot reveal causal effects. A real filing would need fairness audits (e.g. comparing predicted-to-actual cost by protected group) on a much larger, richer dataset, and compliance with local regulation "
  "(Indian IRDAI rules should be checked for the Indian context).", B)]

s += [Paragraph("6. Conclusion", H),
 Paragraph("The recommended model is a transparent linear regression with a smoker&times;BMI interaction (test RMSE about $3,377, R<super>2</super> 0.92, tied with Gradient Boosting). It prices on <b>smoking, BMI and age</b>, "
  "with age and smoker loadings capped, and it leaves out <b>sex and region</b>, because the evidence shows they add nothing to accuracy while adding real fairness risk. "
  "Predictive accuracy tells us what <i>can</i> be priced; fairness tells us what <i>should</i> be.", B)]
doc.build(s)
