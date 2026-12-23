# Uplift Pricing Engine

Production-style causal inference and budget-constrained discount optimization system. It estimates heterogeneous treatment effects (CATE) for discount offers, evaluates uplift models with causal metrics, allocates promotional budget with a MILP optimizer and Lagrangian shadow prices, and serves real-time decisions through a FastAPI endpoint with strict causal guardrails.

## Features

- **Synthetic SCM data generator** with known ground-truth CATE, confounded treatment assignment, and sleeping dogs
- **Leakage-safe data pipeline** with strict temporal cutoff checks and post-treatment feature rejection
- **Five uplift learners** on identical stratified splits:
  - S-Learner, T-Learner, X-Learner (LightGBM, 5-fold cross-fitted)
  - LinearDML, CausalForestDML (EconML + LightGBM nuisances)
- **Causal evaluation metrics**: Qini coefficient, AUUC, Uplift@20%, IPW Policy Value, CATE RMSE, and CATE Spearman correlation
- **Sensitivity analysis**: Rosenbaum bounds and unobserved confounding stress tests
- **Budget optimization**: multi-arm multiple-choice knapsack via SciPy MILP with LP-relaxation shadow price extraction and online dual arm selection
- **Causal guardrails**:
  - Minimum 5-fold stratified cross-fitting
  - Propensity clipping to `[0.05, 0.95]` before IPW
  - Sleeping-dog suppression: negative CATE or negative UCB always receives treatment `0`
  - Strict margin floors
  - Deterministic SHA-256 10% global holdout routed to control
- **FastAPI serving**: `/health`, `/predict-offer`, `/metrics` with audit logging and `<50ms` p95 latency SLA
- **Reproducible CLI**: seeded with `42`; one command runs data prep, benchmarking, policy optimization, artifact export, and an API smoke test

## Results

Benchmark on the identical validation split (2,000 rows; 6,000 train / 2,000 test) saved in `reports/benchmark_summary.json`:

| Model | Qini | AUUC | Uplift@20% | IPW Policy Value | CATE RMSE | CATE Spearman |
|---|---:|---:|---:|---:|---:|---:|
| SLearner | 0.012352 | 0.024801 | 0.140909 | 0.235515 | 0.073794 | 0.841956 |
| TLearner | 0.004597 | 0.009371 | 0.080644 | 0.213081 | 0.154267 | 0.589436 |
| XLearner | 0.010171 | 0.020418 | 0.126263 | 0.229711 | 0.069001 | 0.813525 |
| LinearDML | 0.004482 | 0.009084 | 0.062690 | 0.205763 | 0.146147 | 0.508273 |
| CausalForestDML | 0.010166 | 0.019404 | 0.152934 | 0.229645 | 0.077717 | 0.773255 |

Final policy allocation (`reports/policy_summary.json`):

- Budget: `10.0`
- Expected spend: `9.9999`
- Shadow price: `0.5166`
- Expected profit: `16.9571`
- Negative-CATE assignments: `0`
- Margin-floor violations: `0`
- Holdout count: `203` (`10%` via SHA-256 routing)
- API smoke test: passed

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> On minimal Linux systems, LightGBM may require the system `libgomp` shared library.

### 2. Run the full pipeline

```bash
python run_pipeline.py
```

Optional stage runs:

```bash
python run_pipeline.py --stage data
python run_pipeline.py --stage benchmark
python run_pipeline.py --config configs/config.yaml
```

The pipeline writes:

- `reports/benchmark_summary.json` — five-model comparison table and metrics
- `reports/policy_summary.json` — budget allocation, shadow price, guardrail counts, smoke-test result
- `reports/data_diagnostics.json` — pre/post-IPW covariate balance and propensity overlap
- `reports/audit_log.parquet` — API audit log
- `models/model_artifact.joblib` — fitted model, baseline outcome model, policy metadata

### 3. Run tests

All six phase gates and supporting test suites:

```bash
python -m pytest tests/test_phase_1.py tests/test_phase_2.py tests/test_phase_3.py \
  tests/test_phase_4.py tests/test_phase_5.py tests/test_phase_6.py \
  tests/test_no_leakage.py tests/test_cate_recovery.py \
  tests/test_budget_optimizer.py tests/test_api.py -q
```

Current result: **36 passed**.

## API

Start the service:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health` — service and model readiness
- `POST /predict-offer` — score one user and return CATE estimates and assigned arm
- `GET /metrics` — request counts, p50/p95 latency, holdout rate, arm distribution

Example request:

```bash
curl -X POST http://localhost:8000/predict-offer \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "req-001",
    "user_id": "user-123",
    "features": {
      "x0": 0.1, "x1": -0.2, "x2": 0.3, "x3": 0.4, "x4": 0.0,
      "x5": 0.2, "x6": -0.1, "x7": 0.5, "x8": 0.1, "x9": -0.3,
      "x10": 1.0, "x11": 1.1, "x12": 2.0, "x13": 1.0, "x14": 0.2
    }
  }'
```

Example response:

```json
{
  "request_id": "req-001",
  "user_id": "user-123",
  "cate_estimates": {"0": 0.0, "1": 0.12, "2": 0.18},
  "assigned_arm": 2,
  "shadow_price": 0.5166,
  "expected_profit": 0.08,
  "expected_cost": 0.03,
  "is_holdout": false,
  "model_version": "0.1.0"
}
```

## Project Layout

```text
uplift-pricing-engine/
├── AGENTS.md
├── SKILLS.md
├── IMPLEMENTATION_PLAN.md
├── configs/
│   └── config.yaml
├── data/
├── models/
├── reports/
├── run_pipeline.py
├── src/
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   ├── data/
│   │   ├── diagnostics.py
│   │   ├── loader.py
│   │   └── synthetic_scm.py
│   ├── eval/
│   │   ├── benchmark.py
│   │   ├── metrics.py
│   │   └── sensitivity.py
│   ├── models/
│   │   ├── base.py
│   │   ├── calibration.py
│   │   ├── dml_forest.py
│   │   └── meta_learners.py
│   └── policy/
│       ├── guardrails.py
│       └── optimizer.py
└── tests/
    ├── conftest.py
    ├── test_phase_1.py ... test_phase_6.py
    ├── test_api.py
    ├── test_budget_optimizer.py
    ├── test_cate_recovery.py
    └── test_no_leakage.py
```

## Configuration

Key settings live in `configs/config.yaml`:

- `project.seed` — global deterministic seed (`42`)
- `propensity.clip_min` / `clip_max` — IPW propensity bounds (`0.05` / `0.95`)
- `model.*` — cross-fitting folds, LightGBM, LinearDML, and CausalForestDML settings
- `evaluation.primary_uplift_k` — primary top-k uplift metric (`0.20`)
- `policy.budget` / `margin_floor` / `dual_threshold` — promotion budget and serving thresholds
- `treatments.arms` — control plus discount arms and their cost rates
- `serving.latency_sla_ms` — serving latency SLA (`50` ms)

## Causal Guardrails

This project is intentionally opinionated about causal validity:

- **No classification metrics** such as ROC-AUC or accuracy are used for uplift evaluation
- **Temporal leakage protection** raises `ValueError` for features generated at or after treatment time and for events at/after the configured cutoff
- **Mandatory cross-fitting** requires at least 5 stratified folds; nuisance models and CATE models never share the same fold
- **Sleeping dogs** are strictly suppressed: any negative CATE or negative upper confidence bound receives treatment `0`
- **Budget compliance** is enforced by the MILP solver as a hard constraint
