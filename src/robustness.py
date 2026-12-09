import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    accuracy_score,
    f1_score
)

baseline = pd.read_csv(
    "data/assessment_type_only_predictions.csv"
)

extended = pd.read_csv(
    "data/extended_mining_risk_model_predictions.csv"
)

actual = extended["actual"].to_numpy()
probabilities = extended["probability"].to_numpy()
baseline_probs = baseline["probability"].to_numpy()

assert np.array_equal(actual, baseline["actual"])

# 1. Paired bootstrap analysis
rng = np.random.default_rng(42)

baseline_auc = []
extended_auc = []
auc_improvements = []

negative = np.where(actual == 0)[0]
positive = np.where(actual == 1)[0]

for _ in range(5000):

    indices = np.concatenate([
        rng.choice(
            negative, len(negative), replace=True
        ),
        rng.choice(
            positive, len(positive), replace=True
        )
    ])

    auc_base = roc_auc_score(
        actual[indices],
        baseline_probs[indices]
    )

    auc_extended = roc_auc_score(
        actual[indices],
        probabilities[indices]
    )

    baseline_auc.append(auc_base)
    extended_auc.append(auc_extended)
    auc_improvements.append(
        auc_extended - auc_base
    )

print("BOOTSTRAP ANALYSIS")

for name, values in [
    ("Baseline AUC", baseline_auc),
    ("Extended AUC", extended_auc),
    ("AUC improvement", auc_improvements)
]:

    lower, upper = np.percentile(
        values, [2.5, 97.5]
    )

    print(f"{name}:")
    print(f"95% interval: {lower:.4f} - {upper:.4f}")

# Bootstrap visualization
plt.figure(figsize=(9, 6))

plt.hist(
    extended_auc,
    bins=35,
    edgecolor="black",
    alpha=0.8
)

plt.axvline(
    np.percentile(extended_auc, 2.5),
    linestyle="--",
    color="red"
)

plt.axvline(
    np.percentile(extended_auc, 97.5),
    linestyle="--",
    color="red"
)

plt.title("Bootstrap Distribution of Model ROC-AUC")
plt.xlabel("ROC-AUC")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "figures/bootstrap_auc.png", dpi=300
)

plt.close()

# 2. Classification threshold sensitivity
results = []

for threshold in np.arange(0.05, 0.96, 0.05):

    predicted = (
        probabilities >= threshold
    ).astype(int)

    results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(
            actual, predicted
        ),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
        )
    })

threshold_results = pd.DataFrame(results)

print("\nTHRESHOLD SENSITIVITY")
print(threshold_results.round(3).to_string(index=False))

threshold_results.to_csv(
    "data/threshold_analysis.csv",
    index=False
)

plt.figure(figsize=(9, 6))

for metric in ["precision", "recall", "accuracy", "f1"]:

    plt.plot(
        threshold_results["threshold"],
        threshold_results[metric],
        label=metric.capitalize()
    )

plt.title("Model Performance Across Thresholds")
plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "figures/threshold_sensitivity.png",
    dpi=300
)

plt.close()

# 3. Subgroup analysis
df = pd.read_csv(
    "data/mining_projects_completed.csv"
)

df["submission_date"] = pd.to_datetime(
    df["submission_date"]
)

test = df[
    df["submission_date"].dt.year.between(2022, 2024)
].copy()

# Verify that labels match the exported test predictions
assert np.array_equal(
    test["prolonged_assessment"].to_numpy(),
    actual
)

print("\nSUBGROUP ANALYSIS")

for assessment in ["DIA", "EIA"]:

    mask = (
        test["assessment_type"].to_numpy()
        == assessment
    )

    subgroup_actual = actual[mask]
    subgroup_probs = probabilities[mask]

    print(f"\nAssessment type: {assessment}")
    print(f"Observations: {mask.sum()}")

    if len(np.unique(subgroup_actual)) == 2:

        auc = roc_auc_score(
            subgroup_actual,
            subgroup_probs
        )

        print(f"ROC-AUC: {auc:.4f}")

    else:

        print("ROC-AUC unavailable: only one outcome class.")

print("\nRobustness analysis completed.")
