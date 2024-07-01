# WP4 MAIaaS Platform: T4.3 - MLOps Kserve Template

Template repository for model deployment in MLOps platform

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
