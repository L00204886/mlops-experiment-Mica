| Area | What It Does Now | How to Improve It | Why It Helps |
| --- | --- | --- | --- |
| MLflow Storage | Saves experiment data to a single local SQLite file on one node | Move to PostgreSQL plus S3 or MinIO storage | Multiple servers can share it safely without losing data if a node fails |
| Prediction Logs | Each API pod saves requests to its own temporary CSV file | Save predictions to a shared PostgreSQL database or Kafka stream | Logs aren't wiped when pods restart, and all pods share one drift counter |
| Dataset History | Cleaned CSV files expire in GitHub Actions after 14 days | Store versioned datasets in cloud storage using DVC | You can rebuild or audit any older model months later |
| Retraining Labels | Uses a simulated I.S. 465 formula to score live requests | Match predictions with real engineer lab results later via an ID | Trains on real building inspection outcomes instead of simulated scores |
| Model Approval | Approves any new model scoring above `R² = 0.80` | Compare the new model directly against the current live model | Guarantees a new model only goes live if it actually performs better |
| Traffic Rollout | Switches 100% of production users to the new model at once | Roll out gradually to 5–10% of traffic first (canary release) | Catches unexpected issues on a small slice of traffic before full release |
| API Server | Flask with 1 worker (needed so the local CSV file doesn't clash) | FastAPI (with a shared database) | Handles higher traffic with multiple workers and built-in input checks |
| Drift Checks | Recalculates drift inside the API pod every 2 seconds | Run drift checks on a separate background schedule | Keeps the API focused strictly on serving fast predictions |
| Access Tokens | Uses long-lived GitHub and Docker Hub tokens stored in Secrets | Use short-lived automatic login tokens (GitHub App / OIDC) | Avoids storing permanent passwords that have to be rotated manually |