# causalforest-rs

Zero-dependency Pure `std` Rust (`#![forbid(unsafe_code)]`) heterogeneous treatment-effect, Generalized Random Forests (`grf`), `ranger` random forests, Stata 19 `cate`, heterogeneity inference (`BLP`, `GATES`, `CLAN`, `RATE`), exact depth-$k$ optimal policy trees, and columnar Arrow IPC / Parquet / CSV ingestion engine.

## Feature Coverage

### Generalized Random Forests (`grf`)
- **Honest Causal Forest (`CausalForest`):** Robinson (1988) orthogonalization ($\tilde{Y}, \tilde{W}$), gradient-based heterogeneity splits, Wager-Athey honest sample splitting with bottom-up leaf pruning, optional cluster-robust subsampling, Bag-of-Little-Bootstraps (BLB) half-sample variance and bias-corrected Infinitesimal Jackknife (IJ) standard errors, plus doubly-robust `ATE`, `ATT`/`ATET`, `ATC`, and `ATO` (Li-Morgan-Zaslavsky overlap weights).
- **Multi-Arm Causal Forest (`MultiArmCausalForest`):** $K \ge 2$ discrete treatment arms with vector orthogonalized contrasts and per-contrast BLB SEs.
- **Instrumental Forest (`InstrumentalForest`):** Local IV / CLATE estimation under unobserved confounding with reduced-form split regularization and doubly-robust `LATE`.
- **Causal Survival Forest (`CausalSurvivalForest`):** Cui-Kosorok-Sverdrup-Wager-Zhu (2023) doubly-robust IPCW and censoring-martingale augmented scores under right censoring for **RMST** and **Survival Probability** CATEs.
- **Local Linear Forest (`LocalLinearForest`):** Friedberg-Tibshirani-Athey-Wager (2020) ridge-regularized local linear kernel regression using forest weights $\alpha_i(x)$ with OOB cross-validated $\lambda$ tuning.

### `ranger` Parallel Forests & Columnar I/O
- **Regression, Classification & Probability Forests:** MSE/Gini splitting, OOB MSE / $R^2$ / Brier score, and permutation variable importance.
- **Quantile Regression Forest (`QuantileForest`):** Athey-Tibshirani-Wager (2019) multivariate quantile-relabeling gradient splits and weighted empirical CDF prediction.
- **Survival Forest (`SurvivalForest`):** Exact Ishwaran-Kogalur hypergeometric Log-Rank splits, martingale residual score splits, and Harrell C-index splits with Kaplan-Meier / Nelson-Aalen curve predictions and OOB Harrell C-index.
- **Zero-Dependency Columnar I/O (`ColumnTable`):** Pure-Rust `ARROW1` Arrow IPC reader/writer, minimal `PAR1` Parquet reader (`PLAIN` / `RLE_DICTIONARY`, `UNCOMPRESSED` / `GZIP` via built-in RFC 1951 DEFLATE inflate), and CSV parser.

### Stata 19 `cate`, Heterogeneity Tests & Optimal Policy Trees
- **Cross-Fitted Meta-Learners (`fit_cate`):** `Po` (T-learner), `Aipw`, `DrLearner`, and `RLearner` with deterministic $K$-fold (or cluster-stratified) cross-fitting.
- **Heterogeneity & Calibration (`cate`):** Chernozhukov et al. (2018) Best Linear Projection (`best_linear_projection`), `test_calibration`, Sorted Group ATEs (`gates` with Most-minus-Least contrast & joint Wald $\chi^2$), Classification Analysis (`clan`), and Yadlowsky et al. (2025) `RATE` (`AUTOC`, `QINI`, full `TOC` curve + bootstrap SEs).
- **Exact Depth-$k$ Optimal Policy Trees (`fit_policy_tree`):** Athey & Wager (2021) globally optimal depth $k \le 3$ policy assignment via regret-monotonicity branch-and-bound DP.

## CLI Usage

```bash
cargo build --release
./target/release/causalforest causal --input data.json --trees 200 --variance
./target/release/causalforest cate --input data.json --method dr --folds 5 --gates 4 --rate autoc
./target/release/causalforest instrumental --input iv.json --trees 300 --min-node 15
./target/release/causalforest survival --input surv.json --trees 200 --rule logrank
./target/release/causalforest policy-tree --input rewards.json --depth 2
./target/release/causalforest ingest --input data.csv --out-arrow data.arrow
```

## Measured Verification & Benchmarks (`Apple M5`, `10 threads`)

Verified via `./scripts/verify.sh` (`benchmarks/results.json`):

- **Exact Depth-2 Policy Tree Optimality vs Independent Brute Force (`N=18, p=2, K=3`):** `max_abs_diff = 1.776e-15` (`max_rel_diff = 1.506e-16`)
- **Non-Circular Statistical Validation:**
  - Honest Causal Forest OOB CATE correlation: `0.9852` (RMSE `0.1246`), BLB 95% CI coverage: `0.9200`
  - Instrumental Forest CLATE correlation under confounding: `0.7328`
  - Log-Rank Survival Forest OOB Harrell C-index: `0.7263`
  - Quantile Forest 80% interval OOB coverage: `0.8870`
- **Large-Scale Honest Causal Forest (`N = 50,000, p = 20, 200 trees, 10 threads`):**
  - `causalforest` (Pure Rust `std::thread::scope`): **`2,118.7 ms`** (`314.3 MiB` peak RSS)
  - Python `scikit-learn` (Robinson pipeline, `n_jobs=-1`, `10 threads`): **`10,697.5 ms`** (`498.8 MiB` peak RSS)
  - **Speedup:** **`5.05x`** faster than Python `scikit-learn` while additionally computing honest splitting, OOB CATEs, and BLB standard errors.

## Local Verification

```bash
./scripts/verify.sh
```
