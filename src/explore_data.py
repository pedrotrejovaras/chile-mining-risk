import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/mining_projects_completed.csv")

# Overall probability of prolonged assessment
probability = df["prolonged_assessment"].mean()

print("Overall observed probability:")
print(f"{probability:.2%}")

# Compare assessment types
assessment_stats = df.groupby("assessment_type").agg(
    projects=("duration_days", "count"),
    mean_duration=("duration_days", "mean"),
    median_duration=("duration_days", "median"),
    prolonged_rate=("prolonged_assessment", "mean")
)

print("\nStatistics by assessment type:")
print(assessment_stats.round(3))

# Compare regions
region_stats = df.groupby("region").agg(
    projects=("duration_days", "count"),
    mean_duration=("duration_days", "mean"),
    prolonged_rate=("prolonged_assessment", "mean")
)

print("\nStatistics by region:")
print(region_stats.round(3))

# Plot assessment duration distribution
plt.figure(figsize=(10, 6))

plt.hist(
    df["duration_days"],
    bins=40,
    edgecolor="black",
    alpha=0.8
)

plt.axvline(
    365,
    color="red",
    linestyle="--",
    label="365-day threshold"
)

plt.title("Environmental Assessment Duration in Chile")
plt.xlabel("Assessment Duration (Days)")
plt.ylabel("Number of Submissions")
plt.legend()
plt.tight_layout()

plt.savefig(
    "figures/duration_distribution.png",
    dpi=300
)

plt.close()

# Plot prolonged assessment rates by type
assessment_stats["prolonged_rate"].mul(100).plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Prolonged Assessment Rate by Assessment Type")
plt.ylabel("Percentage of Submissions")
plt.xlabel("Assessment Type")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "figures/risk_by_assessment_type.png",
    dpi=300
)

plt.close()

# Export statistical summaries
assessment_stats.to_csv("data/assessment_statistics.csv")
region_stats.to_csv("data/regional_statistics.csv")

print("\nAnalysis completed successfully.")
