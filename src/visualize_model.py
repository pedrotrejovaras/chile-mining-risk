import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    RocCurveDisplay,
    ConfusionMatrixDisplay
)

baseline = pd.read_csv(
    "data/assessment_type_only_predictions.csv"
)

extended = pd.read_csv(
    "data/extended_mining_risk_model_predictions.csv"
)

# ROC curve comparison
fig, ax = plt.subplots(figsize=(8, 6))

RocCurveDisplay.from_predictions(
    baseline["actual"],
    baseline["probability"],
    name="Baseline Model",
    ax=ax
)

RocCurveDisplay.from_predictions(
    extended["actual"],
    extended["probability"],
    name="Extended Model",
    ax=ax
)

ax.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

ax.set_title("Mining Assessment Risk - ROC Comparison")
ax.legend()
plt.tight_layout()
plt.savefig("figures/roc_comparison.png", dpi=300)
plt.close()

# Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    extended["actual"],
    extended["predicted"],
    display_labels=["Within 1 year", "Over 1 year"],
    cmap="Blues"
)

plt.title("Extended Model - Confusion Matrix")
plt.tight_layout()
plt.savefig("figures/confusion_matrix.png", dpi=300)
plt.close()

# Predicted probability distributions
plt.figure(figsize=(9, 6))

for outcome, label in [
    (0, "Within 1 year"),
    (1, "Over 1 year")
]:
    subset = extended[
        extended["actual"] == outcome
    ]

    plt.hist(
        subset["probability"],
        bins=15,
        alpha=0.6,
        label=label
    )

plt.xlabel("Estimated Probability")
plt.ylabel("Number of Submissions")
plt.title("Predicted Risk by Actual Outcome")
plt.legend()
plt.tight_layout()
plt.savefig("figures/probability_distribution.png", dpi=300)
plt.close()

print("All model visualizations saved.")
