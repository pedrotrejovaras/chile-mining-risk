import pandas as pd

# Load and combine the original datasets
df1 = pd.read_excel("data/sea_mining_2015_2019.xlsx")
df2 = pd.read_excel("data/sea_mining_2020_2025.xlsx")

df = pd.concat([df1, df2], ignore_index=True)

# Rename columns
df.columns = [
    "project_name",
    "web",
    "assessment_type",
    "region",
    "commune",
    "province",
    "project_type",
    "submission_reason",
    "company",
    "investment_usd_m",
    "submission_date",
    "status",
    "decision_date",
    "sector",
    "latitude",
    "longitude"
]

# Remove exact duplicates
df = df.drop_duplicates()

# Convert dates, including Excel serial dates
def clean_date(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(
            series, unit="D", origin="1899-12-30",
            errors="coerce"
        ).dt.normalize()

    return pd.to_datetime(
        series, errors="coerce"
    ).dt.normalize()

df["submission_date"] = clean_date(df["submission_date"])
df["decision_date"] = clean_date(df["decision_date"])

# Convert investment values to numbers
df["investment_usd_m"] = pd.to_numeric(
    df["investment_usd_m"], errors="coerce"
)

# Standardize status labels
df["status"] = df["status"].str.strip()

# Select projects with formal approval or rejection
completed = df[df["status"].isin(
    ["Aprobado", "Rechazado"]
)].copy()

# Calculate assessment duration
completed["duration_days"] = (
    completed["decision_date"]
    - completed["submission_date"]
).dt.days

# Exclude invalid or missing durations
completed = completed.dropna(subset=["duration_days"])
completed = completed[completed["duration_days"] >= 0]

# Define prolonged assessment as more than one year
completed["prolonged_assessment"] = (
    completed["duration_days"] > 365
).astype(int)

# Display results
print("Total submissions:", len(df))
print("Qualified projects:", len(completed))
print("Prolonged assessments:",
      completed["prolonged_assessment"].sum())

print("\nDuration statistics:")
print(completed["duration_days"].describe())

# Export processed datasets
df.to_csv("data/mining_projects_clean.csv", index=False)

completed.to_csv(
    "data/mining_projects_completed.csv", index=False
)

print("\nDatasets saved successfully.")
