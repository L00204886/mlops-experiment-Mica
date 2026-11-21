# MLOps Assessment Specification

**Due Date:** Friday, 11th December 2026 (EOD)

## Overview

Each student is required to design and build a Machine Learning Pipeline using **GitHub Actions**. The design must incorporate at least **4** of the following stages:

- Data Acquisition & Preprocessing
- Model Training & Testing
- Model Deployment
- Continuous Integration (CI)
- Continuous Delivery (CD)
- Continuous Training (CT)

---

## 1. Document Requirements (2 Pages)

- **Introduction:** Overview and details of the use case.
- **MLOps Strategy:** Description of the strategy employed (detailing stages, tooling, and design approach — e.g., is the model baked or fetched?).
- **Branching Strategy:** Must include a description of the branching strategy (even a basic one).
- **Workflows:** Detailed workflows for CI/CD and CT/CM.
- **References:** Academic and technical sources cited.

---

## 2. Artefact Requirements

- **Repository Hosting:** Must be stored on your personal GitHub account and set to **public** until **21st December 2026**.
- **Model Code:** The repository must include training and testing of a machine learning model.
- **API Serving:** The model must be deployed via a Flask API (or equivalent framework).
- **Branching Strategy:** Develop and use a branching strategy appropriate for the use case.
- **GitHub Actions Workflows:** Implement workflows for each stage of the pipeline:
  `Ingestion / Preprocessing` → `Training / Testing` → `Continuous Deployment` → `Retraining`
- **Containerisation:** The application must be deployed as a Docker container.
- **Infrastructure:** The Flask application must be deployed on either a **Google Cloud VM** or a **kind Kubernetes cluster**.

---

## 3. Video Presentation

- **Format:** Record a live demonstration of the pipeline. Your camera must be on, and the presentation should be unscripted (PowerPoint slides are not required).
- **Code Walkthrough:** All program code and workflow scripts must be explained. *Note: No marks will be awarded for a workflow if its code is not explained.*
- **Model Summary:** The model training and testing code does **not** need a line-by-line explanation. Simply mention:
  - What type of model it is
  - How to use it (inputs and outputs)
  - Results and hyperparameters set (if registering the model with MLflow)
- **Deployment Architecture:** Provide a clear description of the deployment architecture (e.g., Kubernetes setup).
