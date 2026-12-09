# Statistical Modeling of Mining Project Risk in Chile

## Overview

This project investigates whether observable project
characteristics can help estimate the risk of prolonged
environmental assessments in the Chilean mining sector.

The motivation is to explore how probability, statistics,
and programming can be applied to regulatory uncertainty
and investment risk in one of Chile's largest industries.

## Research Question

Can assessment type, geographic location, and investment
size help distinguish projects whose environmental
assessments exceed 365 days?

## Data

The dataset consists of 1,089 mining-sector submissions
recorded by Chile's Servicio de Evaluacion Ambiental (SEA)
between 2015 and 2025.

The statistical analysis focuses on 543 submissions
that reached formal approval or rejection.

Source:
https://seia.sea.gob.cl/busqueda/buscarProyecto.php

## Methodology

- Data cleaning and feature engineering
- Exploratory statistical analysis
- Empirical and conditional probability
- Wilson confidence intervals
- Fisher's exact test
- Logistic regression
- Chronological train-test separation
- Paired bootstrap analysis (5,000 iterations)
- Classification threshold sensitivity
- Assessment-type subgroup analysis

## Key Findings

- 29.47% of analyzed assessments exceeded 365 days.
- Median assessment duration was 279 days.
- EIA submissions were 4.10 times as likely as DIA
  submissions to exceed 365 days in the analyzed sample.
- Geographic region and investment size improved
  retrospective model discrimination.

## Model Performance

| Metric | Baseline | Extended Model |
|---|---:|---:|
| Accuracy | 66.02% | 69.90% |
| ROC-AUC | 0.628 | 0.876 |
| Brier Score | 0.2483 | 0.2067 |

The baseline model uses assessment type alone.

The extended model incorporates assessment type,
geographic region, and investment size.

The extended model achieved a DIA-only ROC-AUC of 0.833.

Its 95% bootstrap AUC interval was 0.805 to 0.932.

## Visualizations

### Assessment Duration

![Duration](figures/duration_distribution.png)

### ROC Curve Comparison

![ROC](figures/roc_comparison.png)

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.png)

### Bootstrap Analysis

![Bootstrap](figures/bootstrap_auc.png)

### Threshold Sensitivity

![Thresholds](figures/threshold_sensitivity.png)

## Reproducing the Analysis

Install the required Python dependencies:

    python -m pip install -r requirements.txt

Download the mining-sector Excel exports from SEA,
using all regions, assessment types and statuses.

Save the 2015-2019 and 2020-2025 exports in data/ as:

    sea_mining_2015_2019.xlsx
    sea_mining_2020_2025.xlsx

Run the scripts from the repository root:

    python src/clean_data.py
    python src/explore_data.py
    python src/statistical_analysis.py
    python src/model.py
    python src/visualize_model.py
    python src/robustness.py

## Limitations

- The analysis excludes withdrawn, unresolved, and
  other submissions without formal approval or rejection.
- The mining-sector classification includes different
  types of extraction activities.
- The test sample contains only 103 observations.
- Exploratory analysis preceded model evaluation.
- Potential dependence between submissions from the
  same companies is not explicitly modeled.
- Bootstrap intervals assume independent observations
  within outcome classes and do not include retraining
  uncertainty.
- The 365-day threshold is a research definition,
  not a statutory regulatory deadline.
- Statistical associations do not establish causation.
- Community opposition is not directly measured.
- Further validation is required before practical use.

## Future Development

- Survival analysis for incomplete assessments
- Historical environmental compliance records
- Public participation and community consultation data
- Probability calibration
- Independent temporal validation
- Financial implications of regulatory uncertainty

## Development

This is a learning-oriented research project developed
with AI-assisted coding and statistical guidance.

## Author

Pedro Trejo

Mathematics and Computer Science
New York University

## License

MIT License for the project code.
Third-party data remains subject to its original terms.