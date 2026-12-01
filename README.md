<!--
Module:      DATA_IT901 - Big Data Architecture (2026/27)
Assessment:  Final MLOps Pipeline
Author:      Eamon Foy (L00204886)
-->
# Donegal Mica MLOps — Dedicated ArgoCD GitOps State Branch (`gitops`)

This branch stores **machine-managed Kubernetes Kustomize state** watched by **ArgoCD** (`donegal-mica-testing` and `donegal-mica-production`):

- `k8s/base/` — Base Deployment, Service, and TLS Ingress manifests synced from `main`
- `k8s/overlays/testing/` — Candidate build (`@testing`) validated by the 5-check Stage 3C gate
- `k8s/overlays/production/` — Promoted build (`@production`) running across 2 anti-affinity pods

All Python source code, training/monitoring modules, tests, and GitHub Actions workflows live on **`main`**.
