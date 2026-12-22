[PHASE 1: SCAFFOLD & CONFIG]
  ├── Generate folder structure, requirements.txt, and configs/config.yaml
  ├── Gate 1: Verify `python -c "import econml, lightgbm, scipy, fastapi, pydantic"` succeeds
  │
[PHASE 2: DATA & CAUSAL DIAGNOSTICS]
  ├── Build `src/data/synthetic_scm.py` (known true CATE + selection bias)
  ├── Build `src/data/loader.py` (strict timestamp leak guard + Criteo schema adapter)
  ├── Build `src/data/diagnostics.py` (SMD balance check + propensity clipping)
  ├── Gate 2: Run `pytest tests/test_no_leakage.py` -> Must pass 100%
  │
[PHASE 3: CATE ESTIMATORS & CROSS-FITTING]
  ├── Build `src/models/base.py`, `meta_learners.py` (S/T/X), and `dml_forest.py` (LinearDML, CausalForestDML)
  ├── Build `src/models/calibration.py` (decile CATE calibration + empirical Bayes shrinkage)
  ├── Gate 3: Run `pytest tests/test_cate_recovery.py` -> Verify CausalForestDML/X-Learner beats S-Learner on synthetic CATE RMSE and Spearman rank correlation > 0.75
  │
[PHASE 4: UPLIFT EVALUATION & SENSITIVITY]
  ├── Build `src/eval/metrics.py` (Qini, AUUC, Uplift@20%, IPW Policy Value)
  ├── Build `src/eval/sensitivity.py` (unobserved confounding stress test)
  ├── Gate 4: Generate `reports/benchmark_summary.json` comparing all 5 learners on identical validation splits
  │
[PHASE 5: BUDGET OPTIMIZER & GUARDRAILS]
  ├── Build `src/policy/optimizer.py` (SciPy MILP batch knapsack + dual shadow price lambda)
  ├── Build `src/policy/guardrails.py` (Sleeping Dog filter + margin floor + SHA-256 holdout)
  ├── Gate 5: Run `pytest tests/test_budget_optimizer.py` -> Verify total spend <= B and zero negative-CATE assignments
  │
[PHASE 6: FASTAPI SERVING & END-TO-END CLI]
  ├── Build `src/api/schemas.py` & `src/api/main.py` (`/predict-offer`, `/health`, `/metrics`)
  ├── Build `run_pipeline.py` (trains, evaluates, exports model artifact + lambda*, runs smoke test)
  └── Gate 6: Run `pytest tests/test_api.py` -> Verify p95 response latency < 50ms and deterministic holdout split
