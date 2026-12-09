import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    classification_report
)

# Load cleaned data
df = pd.read_csv("data/mining_projects_completed.csv")

df["submission_date"] = pd.to_datetime(df["submission_date"])
df["decision_date"] = pd.to_datetime(df["decision_date"])

# Transform investment values
df["log_investment"] = np.log1p(
    df["investment_usd_m"].where(
        df["investment_usd_m"] >= 0
    )
)

# Historical training dataset
train = df[
    (df["submission_date"].dt.year <= 2020)
    & (df["decision_date"] <= "2021-12-31")
].copy()

# More recent testing dataset
test = df[
    df["submission_date"].dt.year.between(2022, 2024)
].copy()

target = "prolonged_assessment"

y_train = train[target]
y_test = test[target]

print("Training observations:", len(train))
print("Testing observations:", len(test))


def evaluate_model(name, categorical, numerical):

    features = categorical + numerical

    preprocessor = ColumnTransformer([
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore"
                ))
            ]),
            categorical
        ),
        (
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="median"
                )),
                ("scaler", StandardScaler())
            ]),
            numerical
        )
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000
        ))
    ])

    # Train model
    model.fit(train[features], y_train)

    # Generate predictions
    predictions = model.predict(test[features])

    probabilities = model.predict_proba(
        test[features]
    )[:, 1]

    # Evaluate performance
    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)
    brier = brier_score_loss(y_test, probabilities)

    print(f"\nMODEL: {name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Brier score: {brier:.4f}")

    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    # Save predictions for visualization
    prediction_results = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "predicted": predictions,
        "probability": probabilities
    })

    filename = name.lower().replace(" ", "_")

    prediction_results.to_csv(
        f"data/{filename}_predictions.csv",
        index=False
    )

    return {
        "model": name,
        "accuracy": accuracy,
        "roc_auc": auc,
        "brier_score": brier
    }


# Baseline model
baseline = evaluate_model(
    "Assessment Type Only",
    ["assessment_type"],
    []
)

# Extended model
extended = evaluate_model(
    "Extended Mining Risk Model",
    ["assessment_type", "region"],
    ["log_investment"]
)

# Save model performance
results = pd.DataFrame([baseline, extended])

results.to_csv(
    "data/model_performance.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results.to_string(index=False))

print("\nModel evaluation completed.")
print("Prediction files saved successfully.")
