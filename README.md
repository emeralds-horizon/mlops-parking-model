# Model Card for EMERALDS Parking Occupancy Prediction Models

This document describes two parking occupancy prediction models that are deployed depending on the user request:
- **Hourly model** for mid-term planning (next 7 days)
- **15-minute model** for short-term operational guidance (next 24 hours)

The appropriate model is selected automatically based on the requested prediction horizon and temporal resolution.

---

## Models overview

| Model | Temporal resolution | Prediction horizon | Version |
|------|---------------------|-------------------|---------|
| Parking Occupancy Prediction Model (Hourly) | Hourly | Next 7 days | POP-V01 |
| Parking Occupancy Prediction Model (15-Minute) | 15 minutes | Next 24 hours | POP-V01 |

---

## Shared model details

### Developer contact

AIT – anahid.wachsenegger@ait.ac.at and ATOS - Eviden

### Model family

Extreme Gradient Boosting (XGBoost)

### Geographic coverage

The Hague, Netherlands  
Approx. Latitude: 52.08° N  
Approx. Longitude: 4.31° E  

Coverage includes multiple public and private parking facilities, as well as spill-over (waterfall) effects between nearby parking areas.

### Data coverage

* Training period: 2022–2024  
* Evaluation period: 2025  

### Core input features

* Historical parking occupancy
* Nearby parking occupancies (waterfall effects)
* Weather variables (maximum temperature, precipitation probability)
* Calendar features (hour of day, weekends, holidays, events)

### Preprocessing

* Missing-value handling using KNN-based imputation
* Feature scaling
* Calendar feature encoding

### Explainability

SHAP values are used to explain individual predictions and global feature importance.

### License

Copyright (c) 2025 AIT Austrian Institute of Technology  
SPDX-License-Identifier: MIT

---

## Model A — Parking Occupancy Prediction Model (Hourly)

### Purpose

To predict hourly parking occupancy levels for city-wide parking management, traffic regulation, and operational planning.

### Temporal resolution

Hourly

### Prediction horizon

Up to 7 days ahead (24 × 7 hours)

### Intended users

City operators, traffic management authorities, and urban planners.

### Metrics

* Mean Absolute Percentage Error (MAPE)
* R² (Coefficient of Determination)
* Root Mean Square Error (RMSE)

### Quantitative results

* Precision: 86.29%
* Recall: 82.55%
* R²: 0.8591
* RMSE: 0.1054

### Decision thresholds

Parking availability categories:
* **Red**: ≥ 85% occupancy when the third parking is full
* **Orange**: ≥ 85% occupancy when the second parking is full
* **Yellow**: ≥ 85% occupancy when the first parking is full

### Uncertainty and variability

Prediction uncertainty is handled implicitly by the ensemble-based XGBoost model. Stability and variability are assessed through residual analysis and comparison of predictions across time and parking locations.

---

## Model B — Parking Occupancy Prediction Model (15-Minute)

### Purpose

To predict short-term parking occupancy at fine temporal resolution for real-time operational support.

### Temporal resolution

15 minutes

### Prediction horizon

Next 24 hours

### Intended users

Traffic operators, parking guidance systems, and real-time control applications.

### Metrics

* Precision and Recall (occupancy ≥ 85%)
* R²
* RMSE

### Quantitative results

* Precision: 88.37%
* Recall: 88.74%
* R²: 0.8881
* RMSE: 0.0121

### Decision thresholds

Same parking availability thresholds as the hourly model.

### Uncertainty and variability

Short-term predictions are more sensitive to abrupt changes such as accidents or spontaneous events not present in historical data. Variability is monitored through residual distributions and short-horizon stability checks.

---

## Ethical considerations

### Data privacy

Only aggregated parking occupancy data are used. No personal, vehicle-level, or identifiable information is processed.

### Fairness and bias

The models operate on infrastructure-level data and do not incorporate demographic or personal attributes.

### Environmental impact

Model training was conducted using limited GPU resources and can be executed on CPUs with moderate runtime.

---

## Caveats and recommendations

* Model performance depends heavily on data quality and sensor availability.
* Event annotations significantly influence prediction accuracy.
* At least one year of historical data is recommended for retraining.
* The hourly model is better suited for planning, while the 15-minute model should be used for operational decision-making.

---

## Model selection logic

* **Prediction horizon ≤ 24 hours → 15-minute model**
* **Prediction horizon > 24 hours → Hourly model**

The selection is handled automatically by the prediction service based on the user request.


# WP4 MAIaaS Platform: T4.3 - MLOps Kserve Template

Template repository for model deployment in the MLOps platform

## Authors

ATOS-Eviden

## Things to Keep in Mind

There are two environments: development (staging branch) and production (main branch). The main idea is that staging can receive changes from any branch, but the main branch only receives changes from staging. Both branches, when a `git push` is executed, will deploy an inference model to the Kubernetes cluster (this process typically takes around 10 minutes; you can monitor it in the "Actions" tab).

### Important Files for Creating Inference Models

- **model.py**: Contains the logic for prediction, preprocessing, and loading of pre-trained models (whether from Jupyter notebooks, Kubeflow, or other sources).
- **test_request**: This directory includes three files:
  - **kserve_request_production.py**: Used to make requests to the production inference model.
  - **kserve_request_staging.py**: Used to make requests to the development inference model.
  - **local_request.py**: Used for local testing. Run `model.py` in another terminal before using this.
- **pyproject.toml**: Lists the Python libraries required for the project.
- **poetry.lock**: Ensures the best combinations of library versions are used.
- **Other configuration files**: These are managed by a Kubernetes engineer and include `.workflows`, the `kubernetes` folder, and the `Dockerfile`.

### Endpoints

- **Main/Production Environment**:
  - `KSERVE_MODEL_ENDPOINT`: "https://parking-model.models.kubeflow.emeralds.ari-aidata.eu/v1/models/parking-model:predict"
- **Staging/Development Environment**:
  - `KSERVE_MODEL_ENDPOINT`: "https://parking-model.stagingv2.kubeflow.emeralds.ari-aidata.eu/v1/models/parking-model:predict"

