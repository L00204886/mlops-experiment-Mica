


----

# 1. Create & switch to a feature branch at your new commit (keeps your commit intact)
git checkout -b feature/drift-lifecycle-and-gitops

# 2. Point local `main` back to `origin/main` so it is no longer diverged
git branch -f main origin/main

# 3. Push the feature branch to GitHub and open the Pull Request
git push -u origin feature/drift-lifecycle-and-gitops
gh pr create --base main --head feature/drift-lifecycle-and-gitops \
  --title "feat(mlops): drift-cohort adaptation, GitOps rollback & rulesets" \
  --body "Wires drift-cohort data augmentation, /monitor CI/CD dispatch, Docker Hub-verified rollback, and GitHub rulesets."

# 4. Watch the required Workflow 1 status check pass, then merge & return to main
gh pr checks --watch
gh pr merge --squash --delete-branch
git checkout main && git pull

# 5. Sync `.env` variables/secrets to GitHub Actions (and update rulesets if desired)
make github-secrets
make github-rules



# How to test


## Prerequisite (One-Time Sync)
Make sure the GitHub Actions secrets are synchronized with your local `.env` variables.

Make sure your current main changes are pushed first, then sync GitHub Actions secrets/variables, apply the main + gitops branch rulesets, and ensure your KinD cluster is up:

```bash
# Push latest code to main BEFORE enabling the PR ruleset on main
git status
# (commit & push if you still have local uncommitted edits, then:)
make github-secrets
make github-rules
make kind-up
```

## Test 1: Fast Local CLI Drift & Model Auto-Increment (~15s, No GitHub Push)

Tests 500 → 620 row data adaptation, new dataset_sha256, new onnx_sha256, and MLflow version auto-increment (v1.2.N → v1.2.<N+1>) against your live MLflow (https://mlflow.localtest.me):

```bash
# 1. Baseline train (500 validated rows -> registers Version N as @testing, then promotes to @production)
MLFLOW_TRACKING_URI=https://mlflow.localtest.me make train
MLFLOW_TRACKING_URI=https://mlflow.localtest.me make validate-testing
cat artifacts/model_metadata.json

# 2. Run local Evidently drift check (simulates coastal surge -> 100% >= 30% threshold)
make drift-check

# 3. Trigger drift-adapted retrain (500 + 120 coastal cohort = 620 rows -> auto-increments to Version N+1)
TRIGGER_REASON=automated_drift_retrain MLFLOW_TRACKING_URI=https://mlflow.localtest.me make train
cat artifacts/model_metadata.json
```

What to verify in artifacts/model_metadata.json & https://mlflow.localtest.me:

registered_model_version incremented (N → N+1, so release_tag moved v1.2.N-g<sha7> → v1.2.<N+1>-g<sha7>).
dataset_rows increased 500 → 620, and both dataset_sha256 and onnx_sha256 changed.


## Test 2: Full Closed-Loop Drift Retrain (GitHub Actions → Docker Hub → gitops → ArgoCD)

Tests end-to-end automated Patch bump (v1.2.N → v1.2.<N+1> on the same main commit SHA) via either CLI or the /monitor UI:

Option A — Trigger from /monitor Web UI:

Open https://mica-prod.localtest.me/monitor.
Ensure Auto-Retrain is enabled and click Inject Severe Drift (or Trigger Retrain).

Option B — Trigger Scheduled Stage 4 Workflow from CLI:


```bash
gh workflow run 4-drift-retrain.yml --ref main -f simulate_drift=true -f runner_mode=auto
```

Watch & verify the live handoff (`WF4` → `WF2` → `WF3` → `ArgoCD`):


```bash
# 1. Watch WF4 dispatch WF2 (2-train-register.yml), which automatically chains WF3 (3-build-deploy.yml)
gh run list --limit 5
gh run watch

# 2. Confirm `gitops` received the `testing` then `production` commits while `main` stayed untouched
git fetch origin
git log origin/gitops -n 3 --oneline
git log origin/main -n 2 --oneline

# 3. Confirm Docker Hub has v1.2.<N+1>-g<sha7>, ArgoCD is Synced/Healthy, and production serves v1.2.<N+1>
make k8s-status
curl -ks https://mica-prod.localtest.me/health/deep | python3 -m json.tool
```


## Test 3: Manual Major.Minor Upgrade & GitHub Branch Ruleset Gate (1.2 → 1.3)

Tests that main enforces PR + Workflow 1 CI, and that bumping VERSION upgrades the release track to v1.3.<N+1>-g<newsha>:

```bash
# 1. Create a feature branch and bump Major.Minor in VERSION
git checkout -b feature/release-1.3
echo "1.3" > VERSION
git add VERSION
git commit -m "chore(release): bump VERSION track to 1.3"
git push -u origin feature/release-1.3

# 2. Open a Pull Request against main and watch Workflow 1 gate the PR
gh pr create --base main --head feature/release-1.3 --title "Bump VERSION to 1.3" --body "Verify PR gate and v1.3.x rollout"
gh pr checks --watch

# 3. Merge once green -> automatically chains WF1 -> WF2 -> WF3 -> ArgoCD rollout of v1.3.<N+1>-g<newsha>
gh pr merge --squash --delete-branch
git checkout main && git pull
gh run list --limit 4
```

## Test 4: Manual GitOps Pin / Instant Rollback (and Bad-Tag Safety Check)

Tests pinning or rolling back production directly on origin/gitops without retraining:

```bash
# 1. Inspect available verified tags on Docker Hub
make dockerhub-status

# 2. Verify safety guard: a non-existent tag is rejected BEFORE touching `gitops` (prevents ImagePullBackOff)
IMAGE_TAG=v9.9.9-nonexistent make promote-production

# 3. Roll back (or pin) production to any valid tag from step 1 (replace with an actual tag from dockerhub-status)
IMAGE_TAG=v1.2.1-g7a498c7 make promote-production

# 4. Verify `origin/gitops` updated and ArgoCD rolled `production` to that exact tag
git fetch origin gitops && git log origin/gitops -n 2 --oneline
make k8s-status
```


