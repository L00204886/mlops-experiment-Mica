"""Generate high-resolution SVG and PNG architecture diagrams in diagrams/.

Creates:
- diagrams/end_to_end_mlops_architecture.svg
- diagrams/end_to_end_mlops_architecture.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


DIAGRAMS_DIR = Path(__file__).resolve().parent
SVG_PATH = DIAGRAMS_DIR / "end_to_end_mlops_architecture.svg"
PNG_PATH = DIAGRAMS_DIR / "end_to_end_mlops_architecture.png"


def draw_zone(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    bg_color: str,
    border_color: str,
    title_color: str = "#f8fafc",
) -> None:
    """Draw a large swimlane/execution boundary container box."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.015",
        linewidth=2.0,
        edgecolor=border_color,
        facecolor=bg_color,
        zorder=1,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.012,
        y + h - 0.016,
        title,
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
        va="top",
        ha="left",
        zorder=3,
    )
    if subtitle:
        ax.text(
            x + 0.012,
            y + h - 0.036,
            subtitle,
            fontsize=8.2,
            color="#cbd5e1",
            va="top",
            ha="left",
            zorder=3,
        )


def draw_node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: list[str],
    bg_color: str,
    border_color: str,
    badge: str | None = None,
    badge_color: str = "#38bdf8",
) -> None:
    """Draw a component card inside an execution zone with non-overlapping badge & header."""
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.007,rounding_size=0.010",
        linewidth=1.6,
        edgecolor=border_color,
        facecolor=bg_color,
        zorder=4,
    )
    ax.add_patch(card)

    if badge:
        ax.text(
            x + w - 0.008,
            y + h - 0.010,
            badge,
            fontsize=6.7,
            fontweight="bold",
            color="#0f172a",
            va="top",
            ha="right",
            bbox=dict(
                boxstyle="round,pad=0.20,rounding_size=0.25",
                facecolor=badge_color,
                edgecolor="none",
            ),
            zorder=6,
        )

    ax.text(
        x + 0.010,
        y + h - 0.013,
        title,
        fontsize=8.8,
        fontweight="bold",
        color="#ffffff",
        va="top",
        ha="left",
        zorder=5,
    )

    body_text = "\n".join(body_lines)
    ax.text(
        x + 0.010,
        y + h - 0.038,
        body_text,
        fontsize=7.6,
        color="#e2e8f0",
        va="top",
        ha="left",
        linespacing=1.28,
        zorder=5,
    )


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    color: str = "#38bdf8",
    rad: float = 0.0,
    linestyle: str = "-",
    label_pos: tuple[float, float] | None = None,
) -> None:
    """Draw a directional arrow with an explicit or midpoint pill label."""
    arrow = FancyArrowPatch(
        posA=start,
        posB=end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=7,head_width=4.5",
        linewidth=1.8,
        linestyle=linestyle,
        color=color,
        zorder=8,
    )
    ax.add_patch(arrow)

    if label:
        lx, ly = label_pos if label_pos is not None else (
            (start[0] + end[0]) / 2.0,
            (start[1] + end[1]) / 2.0,
        )
        ax.text(
            lx,
            ly,
            label,
            fontsize=7.3,
            fontweight="bold",
            color="#f8fafc",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.20,rounding_size=0.25",
                facecolor="#0f172a",
                edgecolor=color,
                linewidth=1.1,
            ),
            zorder=10,
        )


def build_diagram() -> None:
    fig, ax = plt.subplots(figsize=(21, 14), dpi=180)
    fig.patch.set_facecolor("#020617")
    ax.set_facecolor("#020617")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Main Title Banner
    ax.text(
        0.015,
        0.982,
        "Donegal Mica Structural Risk MLOps Platform — End-to-End Pipeline & Execution Boundaries",
        fontsize=16.5,
        fontweight="bold",
        color="#f8fafc",
        va="top",
        ha="left",
    )
    ax.text(
        0.015,
        0.955,
        "CSV-Only Data Contracts (Pandera)  •  Leakage Removal (house_id, latent_exposure)  •  In-Cluster MLflow (--serve-artifacts)  •  Model-Baked ONNX Runtime  •  Kustomize + ArgoCD on 3-Node KinD",
        fontsize=9.8,
        color="#94a3b8",
        va="top",
        ha="left",
    )

    # =========================================================================
    # ZONE 1: DEVELOPER & GITHUB SOURCE OF TRUTH (TOP LEFT)
    # =========================================================================
    draw_zone(
        ax,
        x=0.015,
        y=0.725,
        w=0.30,
        h=0.205,
        title="1. Source Control & Branching (GitHub)",
        subtitle="Repo: github.com/L00204886/mlops-experiment-Mica (Public)",
        bg_color="#0f172a",
        border_color="#38bdf8",
    )
    draw_node(
        ax,
        x=0.026,
        y=0.738,
        w=0.132,
        h=0.135,
        title="Feature Branch",
        body_lines=[
            "• Branch: feature/*",
            "• Unified Makefile",
            "• scripts/pipeline.sh",
            "• scripts/kind_cluster.sh",
            "• Triggers Stage 1 CI on PR",
        ],
        bg_color="#1e293b",
        border_color="#38bdf8",
        badge="LOCAL / GIT",
        badge_color="#38bdf8",
    )
    draw_node(
        ax,
        x=0.172,
        y=0.738,
        w=0.132,
        h=0.135,
        title="Main Trunk",
        body_lines=[
            "• Protected main branch",
            "• Code + Kustomize overlays",
            "• k8s/overlays/kind/",
            "• Updated by Stage 3 [skip ci]",
            "• Watched by ArgoCD GitOps",
        ],
        bg_color="#1e293b",
        border_color="#38bdf8",
        badge="GITOPS SOT",
        badge_color="#38bdf8",
    )
    draw_arrow(
        ax,
        start=(0.158, 0.805),
        end=(0.172, 0.805),
        label="PR Merge",
        color="#38bdf8",
        label_pos=(0.165, 0.850),
    )

    # =========================================================================
    # ZONE 2: GITHUB ACTIONS CLOUD RUNNERS (TOP CENTER/RIGHT)
    # =========================================================================
    draw_zone(
        ax,
        x=0.335,
        y=0.725,
        w=0.45,
        h=0.205,
        title="2. GitHub Actions Cloud Runners (Runs on: ubuntu-latest)",
        subtitle="Stateless CI validation, multi-stage Model-Baked Docker build, and Kustomize GitOps manifest promotion",
        bg_color="#13112e",
        border_color="#818cf8",
    )
    draw_node(
        ax,
        x=0.347,
        y=0.738,
        w=0.206,
        h=0.135,
        title="Stage 1: 1-ingest-clean.yml",
        body_lines=[
            "• make ingest-clean && make test",
            "• generate_data.py: 505 rows + defects",
            "• clean_preprocess.py: Drop house_id &",
            "  latent_exposure (Leakage) + Pandera",
            "• pytest (8/8) + SHA-256 -> clean_mica.csv",
        ],
        bg_color="#1e1b4b",
        border_color="#818cf8",
        badge="CLOUD CI",
        badge_color="#818cf8",
    )
    draw_node(
        ax,
        x=0.567,
        y=0.738,
        w=0.206,
        h=0.135,
        title="Stage 3: 3-build-deploy.yml",
        body_lines=[
            "• make docker-build-push & gitops-promote",
            "• Multi-stage Dockerfile bakes:",
            "  artifacts/model.onnx + reference_data.csv",
            "• Updates newTag in k8s/overlays/kind",
            "• Commits [skip ci] back to main branch",
        ],
        bg_color="#1e1b4b",
        border_color="#818cf8",
        badge="CLOUD CD",
        badge_color="#818cf8",
    )

    # =========================================================================
    # ZONE 3: DOCKER HUB REGISTRY (TOP FAR RIGHT)
    # =========================================================================
    draw_zone(
        ax,
        x=0.805,
        y=0.725,
        w=0.18,
        h=0.205,
        title="3. Docker Hub Registry",
        subtitle="Immutable Model-Baked Images",
        bg_color="#172033",
        border_color="#f59e0b",
    )
    draw_node(
        ax,
        x=0.816,
        y=0.738,
        w=0.158,
        h=0.135,
        title="donegal-mica-api",
        body_lines=[
            "• Repo: l00204886/donegal-mica-api",
            "• Tags: :<git-sha> & :latest",
            "• Python 3.11-slim + Gunicorn",
            "• Baked /app/artifacts/model.onnx",
            "• Zero runtime S3/DB dependency",
        ],
        bg_color="#27272a",
        border_color="#f59e0b",
        badge="REGISTRY",
        badge_color="#f59e0b",
    )

    # =========================================================================
    # ZONE 4: 3-NODE KIND KUBERNETES CLUSTER (BOTTOM LARGE CONTAINER)
    # =========================================================================
    draw_zone(
        ax,
        x=0.015,
        y=0.020,
        w=0.97,
        h=0.655,
        title="4. Local 3-Node KinD Kubernetes Cluster (donegal-mica-mlops)",
        subtitle="1 Control-Plane Node (NGINX Ingress Controller) + 2 Dedicated Serving Worker Nodes (Pod Anti-Affinity, Hybrid In-Cluster Runner, MLflow & ArgoCD)",
        bg_color="#071120",
        border_color="#22d3ee",
    )

    # -------------------------------------------------------------------------
    # SUB-ZONE 4A: HYBRID IN-CLUSTER RUNNER & MLFLOW (NAMESPACE: mlops-infra)
    # -------------------------------------------------------------------------
    draw_zone(
        ax,
        x=0.028,
        y=0.355,
        w=0.612,
        h=0.265,
        title="Namespace: mlops-infra — Hybrid In-Cluster Runner & MLflow Server",
        subtitle="Self-hosted runner pod executes Stage 2 & Stage 4 inside KinD (fallback to ubuntu-latest if KinD is stopped)",
        bg_color="#042f2e",
        border_color="#34d399",
    )
    draw_node(
        ax,
        x=0.038,
        y=0.368,
        w=0.190,
        h=0.195,
        title="Stage 2: Train & Export",
        body_lines=[
            "• Workflow: 2-train-register.yml",
            "• Runs in: github-actions-runner pod",
            "• Target: make train (src/train.py)",
            "• 80/20 Split + RandomForestRegressor",
            "• 5-Fold CV (R² = 0.9697 ± 0.0125)",
            "• Gate: R² >= 0.80 (Holdout R²=0.9454)",
            "• skl2onnx -> artifacts/model.onnx",
            "• Parity Diff: 0.0000014 vs sklearn",
        ],
        bg_color="#064e3b",
        border_color="#34d399",
        badge="IN-CLUSTER CT",
        badge_color="#34d399",
    )
    draw_node(
        ax,
        x=0.238,
        y=0.368,
        w=0.198,
        h=0.195,
        title="MLflow Tracking & Registry",
        body_lines=[
            "• Service: mlflow-tracking:5000 (PVC)",
            "• Ingress: http://mlflow.localtest.me:8080",
            "• Exp: donegal-mica-risk-prediction",
            "• Dataset Lineage: mlflow.data (Train/Eval)",
            "• Inferred ModelSignature + Input Example",
            "• Plots: Feature Importance & Residuals",
            "• Contract: pandera_schema_contract.json",
            "• Model: donegal-mica-rf-onnx (@champion)",
        ],
        bg_color="#3b0764",
        border_color="#c084fc",
        badge="MLFLOW v2",
        badge_color="#c084fc",
    )
    draw_node(
        ax,
        x=0.446,
        y=0.368,
        w=0.184,
        h=0.195,
        title="Stage 4: Drift Retraining",
        body_lines=[
            "• Workflow: 4-drift-retrain.yml",
            "• Runs in: github-actions-runner pod",
            "• Target: make drift-retrain (Cron/Manual)",
            "• src/drift_monitor.py (Evidently AI)",
            "• Compares reference_data.csv baseline",
            "  vs. live/simulated feature distributions",
            "• Publishes artifacts/drift_report.html",
            "• Drift >= 30% -> triggers Stage 2",
        ],
        bg_color="#064e3b",
        border_color="#34d399",
        badge="DRIFT & CM",
        badge_color="#34d399",
    )

    # -------------------------------------------------------------------------
    # SUB-ZONE 4B: ARGOCD GITOPS CONTROL PLANE (NAMESPACE: argocd)
    # -------------------------------------------------------------------------
    draw_zone(
        ax,
        x=0.654,
        y=0.355,
        w=0.318,
        h=0.265,
        title="Namespace: argocd — GitOps Continuous Delivery",
        subtitle="Ingress: http://argocd.localtest.me:8080 (Automated Sync & Self-Heal)",
        bg_color="#3b1508",
        border_color="#fb923c",
    )
    draw_node(
        ax,
        x=0.666,
        y=0.368,
        w=0.294,
        h=0.195,
        title="ArgoCD Application Controller",
        body_lines=[
            "• App: donegal-mica-risk-platform (k8s/argocd-app.yaml)",
            "• Watched Repo: L00204886/mlops-experiment-Mica (main)",
            "• Watched Kustomize Overlay: k8s/overlays/kind",
            "• Sync Policy: automated (prune: true, selfHeal: true)",
            "• Detects commit from Stage 3 (gitops-promote)",
            "• Performs zero-downtime rolling update across",
            "  donegal-mica-mlops-worker & worker2 nodes",
            "• Gates traffic on /health/deep canary probe",
        ],
        bg_color="#571d09",
        border_color="#fb923c",
        badge="ARGOCD GITOPS",
        badge_color="#fb923c",
    )

    # -------------------------------------------------------------------------
    # SUB-ZONE 4C: 3-NODE KUBERNETES TOPOLOGY (CONTROL-PLANE + 2 WORKERS)
    # -------------------------------------------------------------------------
    # Node 1: Control-Plane + NGINX Ingress
    draw_zone(
        ax,
        x=0.028,
        y=0.038,
        w=0.295,
        h=0.285,
        title="Node 1: donegal-mica-mlops-control-plane",
        subtitle="Namespace: ingress-nginx (label: ingress-ready=true)",
        bg_color="#0f172a",
        border_color="#38bdf8",
    )
    draw_node(
        ax,
        x=0.039,
        y=0.052,
        w=0.273,
        h=0.215,
        title="NGINX Ingress Controller (:8080 / :8443)",
        body_lines=[
            "• Single unified entry point for all cluster UIs & APIs:",
            "  1. http://mica.localtest.me:8080 (or localhost:8080)",
            "     -> donegal-mica-api ClusterIP Service (:5000)",
            "  2. http://mlflow.localtest.me:8080",
            "     -> mlflow-tracking ClusterIP Service (:5000)",
            "  3. http://argocd.localtest.me:8080",
            "     -> argocd-server ClusterIP Service (:80)",
            "• proxy-body-size: 50m for MLflow HTTP artifact uploads",
        ],
        bg_color="#1e293b",
        border_color="#38bdf8",
        badge="INGRESS",
        badge_color="#38bdf8",
    )

    # Node 2: Serving Worker 1
    draw_zone(
        ax,
        x=0.338,
        y=0.038,
        w=0.310,
        h=0.285,
        title="Node 2: donegal-mica-mlops-worker (Worker #1)",
        subtitle="Namespace: default — Pod Anti-Affinity Serving Replica #1",
        bg_color="#091e2c",
        border_color="#22d3ee",
    )
    draw_node(
        ax,
        x=0.349,
        y=0.052,
        w=0.288,
        h=0.215,
        title="Pod Replica 1: donegal-mica-api",
        body_lines=[
            "• Gunicorn (2 workers) + onnxruntime.InferenceSession",
            "• GET / : Tailwind Donegal UI (4 property presets)",
            "• POST /predict : Validates 6 features, runs ONNX,",
            "  returns mica_risk_score (0-10), risk_tier, priority",
            "• GET /health : Fast Kubernetes Liveness Probe (200 OK)",
            "• GET /health/deep : Canary Readiness Probe running",
            "  live 2004 High-Risk prediction (~0.16 ms latency)",
            "• GET /metrics : Prometheus counters, histograms, gauges",
        ],
        bg_color="#0f2942",
        border_color="#22d3ee",
        badge="ONNX POD 1",
        badge_color="#22d3ee",
    )

    # Node 3: Serving Worker 2
    draw_zone(
        ax,
        x=0.662,
        y=0.038,
        w=0.310,
        h=0.285,
        title="Node 3: donegal-mica-mlops-worker2 (Worker #2)",
        subtitle="Namespace: default — Pod Anti-Affinity Serving Replica #2",
        bg_color="#091e2c",
        border_color="#22d3ee",
    )
    draw_node(
        ax,
        x=0.673,
        y=0.052,
        w=0.288,
        h=0.215,
        title="Pod Replica 2: donegal-mica-api",
        body_lines=[
            "• Scheduled on separate worker via podAntiAffinity",
            "• Baked /app/artifacts/model.onnx (1.65 MB)",
            "• Baked /app/artifacts/reference_data.csv (400 rows)",
            "• Appends live predictions to /app/data/inference_logs.csv",
            "• ServiceMonitor scrapes /metrics every 15s:",
            "  - mica_predictions_total{risk_tier}",
            "  - mica_prediction_latency_seconds",
            "  - mica_health_check_failures_total",
        ],
        bg_color="#0f2942",
        border_color="#22d3ee",
        badge="ONNX POD 2",
        badge_color="#22d3ee",
    )

    # =========================================================================
    # ARROWS CONNECTING ALL STAGES & ZONES (POSITIONED IN GAPS TO AVOID OVERLAP)
    # =========================================================================
    # 1. Git -> Stage 1
    draw_arrow(
        ax,
        start=(0.304, 0.805),
        end=(0.347, 0.805),
        label="1. Push / PR",
        color="#38bdf8",
        label_pos=(0.325, 0.848),
    )

    # 2. Stage 1 -> Stage 2 (clean_mica.csv artifact)
    draw_arrow(
        ax,
        start=(0.415, 0.738),
        end=(0.130, 0.563),
        label="2. clean_mica.csv (workflow_run)",
        color="#34d399",
        rad=-0.08,
        label_pos=(0.235, 0.698),
    )

    # 3. Stage 2 -> MLflow Server
    draw_arrow(
        ax,
        start=(0.228, 0.465),
        end=(0.238, 0.465),
        label="3. Log & Register",
        color="#c084fc",
        label_pos=(0.233, 0.580),
    )

    # 4. Stage 2 -> Stage 3 (model.onnx + reference_data.csv)
    draw_arrow(
        ax,
        start=(0.175, 0.563),
        end=(0.640, 0.738),
        label="4. model.onnx + reference_data.csv",
        color="#818cf8",
        rad=-0.08,
        label_pos=(0.465, 0.698),
    )

    # 5. Stage 3 -> Docker Hub
    draw_arrow(
        ax,
        start=(0.773, 0.805),
        end=(0.816, 0.805),
        label="5. Push Image",
        color="#f59e0b",
        label_pos=(0.794, 0.848),
    )

    # 6. Stage 3 -> GitHub main ([skip ci] Kustomize tag update)
    draw_arrow(
        ax,
        start=(0.670, 0.873),
        end=(0.238, 0.873),
        label="6. Commit Kustomize newTag [skip ci]",
        color="#38bdf8",
        rad=-0.16,
        label_pos=(0.454, 0.938),
    )

    # 7. GitHub main -> ArgoCD
    draw_arrow(
        ax,
        start=(0.265, 0.738),
        end=(0.770, 0.563),
        label="7. GitOps Watch (k8s/overlays/kind)",
        color="#fb923c",
        rad=0.06,
        label_pos=(0.680, 0.698),
    )

    # 8. ArgoCD -> Worker Nodes 1 & 2
    draw_arrow(
        ax,
        start=(0.750, 0.368),
        end=(0.515, 0.267),
        label="8. Reconcile Replicas",
        color="#fb923c",
        rad=-0.05,
        label_pos=(0.625, 0.338),
    )
    draw_arrow(
        ax,
        start=(0.820, 0.368),
        end=(0.820, 0.267),
        label="Reconcile",
        color="#fb923c",
        label_pos=(0.820, 0.338),
    )

    # 9. NGINX Ingress -> Worker Replicas
    draw_arrow(
        ax,
        start=(0.312, 0.160),
        end=(0.349, 0.160),
        label="Route :8080",
        color="#22d3ee",
        label_pos=(0.330, 0.195),
    )

    # 10. Serving Pods -> Stage 4 Drift Monitor -> Stage 2 Retraining Loop
    draw_arrow(
        ax,
        start=(0.538, 0.267),
        end=(0.538, 0.368),
        label="9. inference_logs.csv",
        color="#34d399",
        linestyle="--",
        label_pos=(0.510, 0.338),
    )
    draw_arrow(
        ax,
        start=(0.538, 0.563),
        end=(0.115, 0.563),
        label="10. Drift >= 30% -> gh workflow run 2-train-register.yml (CT Loop)",
        color="#10b981",
        rad=-0.12,
        linestyle="--",
        label_pos=(0.355, 0.642),
    )

    fig.savefig(SVG_PATH, format="svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(PNG_PATH, format="png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[generate_architecture_diagram] Saved SVG to {SVG_PATH}")
    print(f"[generate_architecture_diagram] Saved PNG to {PNG_PATH}")


if __name__ == "__main__":
    build_diagram()
