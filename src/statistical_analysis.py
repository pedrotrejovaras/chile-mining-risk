import pandas as pd
import numpy as np
from scipy.stats import fisher_exact, binomtest

df = pd.read_csv("data/mining_projects_completed.csv")

# Conditional probability by assessment type
print("CONDITIONAL PROBABILITY")

for assessment in ["DIA", "EIA"]:
    subset = df[df["assessment_type"] == assessment]

    n = len(subset)
    prolonged = int(subset["prolonged_assessment"].sum())
    probability = prolonged / n

    interval = binomtest(prolonged, n).proportion_ci(
        confidence_level=0.95,
        method="wilson"
    )

    print(f"\nAssessment type: {assessment}")
    print(f"Sample size: {n}")
    print(f"Observed probability: {probability:.2%}")
    print(f"95% confidence interval: "
          f"{interval.low:.2%} - {interval.high:.2%}")

# Statistical significance
table = pd.crosstab(
    df["assessment_type"],
    df["prolonged_assessment"]
)

odds_ratio, p_value = fisher_exact(table)

print("\nHYPOTHESIS TESTING")
print(table)
print(f"Fisher's exact test p-value: {p_value:.6e}")

# Relative risk
risk = df.groupby("assessment_type")[
    "prolonged_assessment"
].mean()

relative_risk = risk["EIA"] / risk["DIA"]

print(f"Relative risk: {relative_risk:.2f}")

# Control for assessment type by examining DIA separately
dia = df[df["assessment_type"] == "DIA"].copy()

# Investment size analysis
dia = dia.dropna(subset=["investment_usd_m"])
dia = dia[dia["investment_usd_m"] > 0].copy()

dia["investment_group"] = pd.qcut(
    dia["investment_usd_m"],
    q=4,
    duplicates="drop"
)

investment_stats = dia.groupby(
    "investment_group", observed=True
).agg(
    submissions=("duration_days", "count"),
    median_investment=("investment_usd_m", "median"),
    median_duration=("duration_days", "median"),
    prolonged_rate=("prolonged_assessment", "mean")
)

print("\nINVESTMENT SIZE ANALYSIS — DIA ONLY")
print(investment_stats.to_string())

# Regional analysis within DIA
regional_stats = dia.groupby("region").agg(
    submissions=("duration_days", "count"),
    prolonged_rate=("prolonged_assessment", "mean")
)

# Avoid reporting very small regional samples
regional_stats = regional_stats[
    regional_stats["submissions"] >= 10
]

print("\nREGIONAL ANALYSIS — DIA ONLY")
print(regional_stats.sort_values(
    "prolonged_rate", ascending=False
).to_string())

# Save findings
investment_stats.to_csv(
    "data/investment_risk_statistics.csv"
)

regional_stats.to_csv(
    "data/conditional_regional_statistics.csv"
)

print("\nStatistical analysis completed.")
