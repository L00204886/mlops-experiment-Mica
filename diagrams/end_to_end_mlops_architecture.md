# Donegal Mica MLOps Pipeline — High-Level Architecture

This diagram illustrates the 6-stage Donegal Mica Machine Learning Pipeline and its 5 supporting platform layers. It is designed as a clean, presentation-ready visual overview for the video walkthrough and assessment report.

![Donegal Mica MLOps Pipeline Architecture](end_to_end_mlops_architecture.svg)

---

## Simple Mermaid Overview

```mermaid
flowchart LR
    S1["01. Data Ingestion<br/>(Raw CSV Generator)"] --> S2["02. Data Preparation<br/>(Pandera & Leakage Drop)"]
    S2 --> S3["03. Model Training<br/>(Random Forest & MLflow)"]
    S3 --> S4["04. Evaluation & ONNX<br/>(R² >= 0.80 Gate & Export)"]
    S4 --> S5["05. Deployment<br/>(Model-Baked Docker & KinD)"]
    S5 --> S6["06. Monitoring<br/>(Canary Probe & Evidently)"]
    S6 -->|"Drift Detected -> Retrain"| S1
```

---

## Quick Presentation Talking Points (1 Sentence Per Stage)

1. **01 — Data Ingestion:** Generates 500 synthetic Donegal housing records with realistic dirty-data defects (`data/raw/mica_houses.csv`).
2. **02 — Data Preparation:** Cleans defects, removes `house_id` and `latent_exposure` to prevent target leakage, and validates the schema with **Pandera** (`data/processed/clean_mica.csv`).
3. **03 — Model Training:** Trains a `RandomForestRegressor` on an 80/20 split and logs parameters, metrics, and dataset SHA-256 lineage to **MLflow**.
4. **04 — Evaluation & ONNX Export:** Enforces the automated **`R² >= 0.80` quality gate** (`R² = 0.9454`), runs `pytest`, and compiles the model to **ONNX** (`artifacts/model.onnx`).
5. **05 — Model-Baked Deployment:** Bakes `model.onnx` and `reference_data.csv` into a multi-stage **Flask + Gunicorn Docker image** and deploys to the **KinD Kubernetes cluster** via **Kustomize** and **ArgoCD**.
6. **06 — Continuous Monitoring:** Exposes a live **`/health/deep` canary prediction probe**, **Prometheus** metrics, and **Evidently** drift detection that automatically triggers retraining when feature drift exceeds threshold.
