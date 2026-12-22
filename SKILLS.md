# \# SKILLS.md — Domain Capabilities \& Implementation Procedures

# 

# \## Skill 1: Synthetic Structural Causal Model (SCM) \& Data Diagnostics

# \- \*\*Purpose:\*\* Generate ground-truth benchmark data with known heterogeneous treatment effects $\\tau(x)$, confounding bias, and nonlinear covariates so estimator accuracy can be mathematically verified before running on observational logs.

# \- \*\*Procedure:\*\*

# &#x20; 1. Generate covariates $X \\in \\mathbb{R}^{N \\times 15}$ (mix of continuous normal/log-normal and categorical segments).

# &#x20; 2. Define true propensity $e(x) = \\sigma(0.8 x\_0 - 0.5 x\_1 + 0.3 x\_2 x\_3)$ to simulate selection bias.

# &#x20; 3. Define baseline outcome $\\mu\_0(x) = \\sigma(-1.2 + 0.6 x\_0 + 0.4 \\sin(x\_1) - 0.3 x\_4)$.

# &#x20; 4. Define true CATE $\\tau(x) = 0.25 \\cdot \\mathbb{I}(x\_0 > 0) \\cdot \\tanh(x\_2) - 0.15 \\cdot \\mathbb{I}(x\_3 > 1.0)$ (explicitly creating Persuadables, Sure Things, Lost Causes, and Sleeping Dogs).

# &#x20; 5. Compute Standardized Mean Differences (SMD) pre- and post-IPW; verify post-IPW $|SMD| < 0.10$ across all features.

# 

# \## Skill 2: Cross-Fitted Meta-Learners \& Double Machine Learning (EconML)

# \- \*\*Purpose:\*\* Estimate Conditional Average Treatment Effects $\\hat{\\tau}(x)$ without regularization bias.

# \- \*\*Procedure:\*\*

# &#x20; 1. Implement `S-Learner`, `T-Learner`, and `X-Learner` using `LGBMRegressor` / `LGBMClassifier` with early stopping.

# &#x20; 2. Implement `LinearDML` and `CausalForestDML` from `econml.dml` using LightGBM nuisance models (`model\_y`, `model\_t`) with `cv=5` and `discrete\_treatment=True`.

# &#x20; 3. Expose a uniform `.fit(X, T, Y)` and `.predict\_cate(X) -> np.ndarray` interface across all estimators.

# &#x20; 4. For `CausalForestDML`, also expose `.predict\_cate\_interval(X, alpha=0.10)` returning `(lower, upper)` bounds.

# 

# \## Skill 3: Uplift Evaluation \& Policy Value Engine

# \- \*\*Purpose:\*\* Rank models on incremental causal lift rather than baseline outcome prediction.

# \- \*\*Procedure:\*\*

# &#x20; 1. Sort validation cohort descending by $\\hat{\\tau}(x)$.

# &#x20; 2. Compute cumulative incremental conversions: $U(k) = \\left(\\frac{Y\_T(k)}{N\_T(k)} - \\frac{Y\_C(k)}{N\_C(k)}\\right) \\cdot (N\_T(k) + N\_C(k))$.

# &#x20; 3. Integrate area between the model uplift curve and the random-targeting diagonal to compute \*\*AUUC\*\* and \*\*Qini Coefficient\*\*.

# &#x20; 4. Compute \*\*IPW Policy Value\*\*: $\\hat{V}(\\pi) = \\frac{1}{N} \\sum\_{i=1}^N \\frac{\\mathbb{I}(T\_i = \\pi(X\_i))}{\\hat{e}(T\_i \\mid X\_i)} \\cdot \\text{NetMargin}(Y\_i, T\_i)$.

# 

# \## Skill 4: Budget-Constrained Multi-Arm Policy Optimizer

# \- \*\*Purpose:\*\* Allocate discrete discount tiers $t \\in \\{0, 1, 2\\}$ (0%, 10%, 20% off) under a hard total promotional budget $B$.

# \- \*\*Procedure:\*\*

# &#x20; 1. For each user $i$ and arm $t$, compute expected incremental net profit:

# &#x20;    $$\\Delta \\Pi\_{i,t} = \\hat{\\tau}\_{i,t} \\cdot m\_0 - (\\mu\_{0,i} + \\hat{\\tau}\_{i,t}) \\cdot c\_t$$

# &#x20;    where $m\_0$ is baseline gross margin and $c\_t$ is discount cost.

# &#x20; 2. Filter out any arm where $\\Delta \\Pi\_{i,t} \\le 0$ or $\\hat{\\tau}\_{i,t} < 0$.

# &#x20; 3. \*\*Batch Solver:\*\* Formulate a Multiple-Choice Knapsack Problem (MCKP) using `scipy.optimize.milp` with binary decision variables $z\_{i,t} \\in \\{0,1\\}$, $\\sum\_t z\_{i,t} \\le 1$, and $\\sum\_{i,t} c\_t (\\mu\_{0,i} + \\hat{\\tau}\_{i,t}) z\_{i,t} \\le B$.

# &#x20; 4. \*\*Online Dual Solver:\*\* Extract the shadow price $\\lambda^\*$ from the batch solver so real-time FastAPI requests assign $t^\* = \\arg\\max\_t (\\Delta \\Pi\_{i,t} - \\lambda^\* \\cdot \\text{ExpectedCost}\_{i,t})$ in $O(K)$ time.

# 

# \## Skill 5: Low-Latency FastAPI Policy Serving

# \- \*\*Purpose:\*\* Serve personalized treatment decisions with deterministic holdout randomization and audit logging.

# \- \*\*Procedure:\*\*

# &#x20; 1. Route 10% of incoming traffic (via deterministic SHA-256 hash of `user\_id`) to `treatment = 0` (`is\_holdout = True`) for continuous unbiased online measurement.

# &#x20; 2. Score remaining 90% using the serialized CATE estimator and dual shadow price $\\lambda^\*$.

# &#x20; 3. Enforce latency budget `< 50ms` per request and log `(request\_id, user\_id, cate\_estimates, assigned\_arm, shadow\_price, is\_holdout)` to Parquet/DuckDB.



