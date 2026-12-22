# AGENTS.md — Autonomous Coding Agent Operating Rules

## 1. Project Identity & Objective
You are building `uplift-pricing-engine`, a production-grade Causal Inference & Uplift Modeling system for dynamic discount/retention optimization. Every module must prioritize **causal validity** (zero post-treatment leakage, cross-fitted nuisance models, positivity enforcement) over raw predictive accuracy.

## 2. Environment & Platform Rules (Windows)
- Target OS: Windows (`cmd` / PowerShell). Use `pathlib.Path` exclusively for all file paths; never hardcode forward-slash POSIX paths or Unix-only shell commands (`rm -rf`, `grep`, `export`).
- Python Version: Python 3.11+. Always run commands through the active virtual environment (`python -m pytest`, `python -m uvicorn`).
- Deterministic Seeds: Set `np.random.seed(42)` and pass `random_state=42` to all LightGBM, scikit-learn, and EconML estimators.

## 3. Non-Negotiable Causal ML Guardrails
1. **Strict Temporal Cutoff:** Any feature generated at or after treatment timestamp `t_treat` MUST raise a `ValueError` in the data pipeline.
2. **Mandatory Cross-Fitting:** Never fit nuisance models ($\hat{\mu}_0, \hat{\mu}_1, \hat{e}$) and CATE models ($\hat{\tau}$) on the same data fold. Use minimum 5-fold stratified cross-fitting.
3. **Propensity Clipping:** Clip estimated propensity scores $\hat{e}(x)$ to `[0.05, 0.95]` before inverse propensity weighting to prevent variance explosion.
4. **No Standard Classification Metrics for Uplift:** Never evaluate uplift models using ROC-AUC or accuracy. Use Qini coefficient, AUUC, Uplift@top-20%, and IPW Policy Value.
5. **Sleeping Dog Protection:** The policy allocator must strictly assign `treatment = 0` to any user whose upper confidence bound or shrunk $\hat{\tau}(x) < 0$.

## 4. Execution Protocol & Definition of Done
- Build strictly in the phase order defined in `IMPLEMENTATION_PLAN.md`.
- Do NOT proceed to Phase $N+1$ until `python -m pytest tests/test_phase_N.py` exits with code `0`.
- Every function must include Python type annotations and Google-style docstrings.
- Validate all external inputs and API payloads with Pydantic v2 (`BaseModel`).
