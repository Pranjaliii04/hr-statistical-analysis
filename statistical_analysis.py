"""Week 2 HR Data Analyst Task: Statistical Analysis & Trend Identification."""
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/hr_dataset_week2.csv")

print("=== DESCRIPTIVE STATISTICS ===")
num_cols = ["Age", "Tenure_Years", "Monthly_or_Annual_Salary_USD", "Training_Hours",
            "Engagement_Score", "Performance_Score", "Overtime_Hours"]
for col in num_cols:
    s = df[col]
    iqr = s.quantile(0.75) - s.quantile(0.25)
    print(f"{col:30s} | Mean={s.mean():9.2f} | Median={s.median():9.2f} | SD={s.std():8.2f} | IQR={iqr:8.2f} | Skew={stats.skew(s):6.3f}")

print("\n=== INFERENTIAL STATISTICS ===")
r_pe, p_pe = stats.pearsonr(df["Performance_Score"], df["Engagement_Score"])
print(f"Pearson r (Performance vs Engagement): r={r_pe:.4f}, p={p_pe:.4e}")

f_stat, p_anova = stats.f_oneway(*[g["Performance_Score"].values for _, g in df.groupby("Department")])
print(f"One-Way ANOVA (Performance across Depts): F={f_stat:.4f}, p={p_anova:.4f}")

eng_yes = df.loc[df["Attrition"] == "Yes", "Engagement_Score"]
eng_no = df.loc[df["Attrition"] == "No", "Engagement_Score"]
t_stat, p_ttest = stats.ttest_ind(eng_yes, eng_no, equal_var=False)
print(f"Welch t-test (Engagement by Attrition): t={t_stat:.4f}, p={p_ttest:.4e}")

ct = pd.crosstab(df["Department"], df["Attrition"])
chi2, p_chi2, dof, _ = stats.chi2_contingency(ct)
print(f"Chi-Square (Department vs Attrition): chi2={chi2:.4f}, dof={dof}, p={p_chi2:.4f}")
