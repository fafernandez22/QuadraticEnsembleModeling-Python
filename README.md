# QuadraticEnsembleModeling-Python

Python implementations of six ensemble regression methods proposed in two papers:

1. Pérez-Rodríguez, J., Fernández-Navarro, F., & Ashley, T. (2023). Estimating ensemble weights for bagging regressors based on the mean–variance portfolio framework. *Expert Systems with Applications*, 229, 120462. [DOI](https://doi.org/10.1016/j.eswa.2023.120462)
2. Durán-Rosal, A. M., Ashley, T., Pérez-Rodríguez, J., & Fernández-Navarro, F. (2025). Global and Diverse Ensemble model for regression. *Neurocomputing*, 647, 130520. [DOI](https://doi.org/10.1016/j.neucom.2025.130520)

The repository includes the proposed aggregation methods only. Bootstrap sampling and standard base regressors are supporting components; the comparison ensembles reported in the papers are not implemented. This is a new, AI-assisted Python reimplementation prepared in December 2026 from the published formulations, not the original experimental software.

## Methods

| Method | Objective | Weight constraints | Reference |
| --- | --- | --- | --- |
| EMVNSC | Mean–variance of squared errors | Sum = 1, nonnegative | ESWA, Eq. 8 |
| EDMVNSC | Mean–variance + squared weight penalty | Sum = 1, nonnegative | ESWA, Eqs. 9–10 |
| EUMV | Mean–variance of squared errors | Sum = 1, signed | ESWA, Eqs. 11–16 |
| EUDMV | Mean–variance + squared weight penalty | Sum = 1, signed | ESWA, Eqs. 17–21 |
| GDEM-NC | Ensemble squared error minus negative-correlation diversity term | Sum = 1, nonnegative | Neurocomputing, Sec. 3.2.1 / Alg. 2 |
| GDEM-SPC | Ensemble squared error plus squared inner-product diversity surrogate | Sum = 1, nonnegative | Neurocomputing, Sec. 3.2.2 / Alg. 3 |

## Installation and example

Python 3.12 was used for testing. The included CSV is the only dataset; no downloads are required.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Optional, used for the verified run on macOS/Linux:
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python run_experiment.py
python verify_results.py
```

From the repository directory (or after installing it with `python -m pip install -e .`):

```python
from pystacking import StackingRegressor
from run_experiment import load_data

X, y = load_data()
model = StackingRegressor("EUDMV", lam=0.1, delta=0.1, seed=42)
model.fit(X[:240], y[:240])
predictions = model.predict(X[240:])
print(model.weights_)
print(model.diagnostics_)
```

To estimate aggregation weights from an existing validation prediction matrix:

```python
from pystacking import estimate_weights

# F: validation rows x base learners; y_val: validation target vector.
weights, diagnostics = estimate_weights(F, y_val, "GDEM-NC", lam=0.3)
```

By default, the ESWA family uses ten ordinary least-squares learners; the GDEM family uses five heterogeneous shallow learners as in Neurocomputing Table 4. A list of custom scikit-learn-compatible regressors can be supplied via `estimators`. This interface also permits using precomputed validation predictions from other base learners without implementing their training algorithms here.

## Mathematical specification

Let F be the validation prediction matrix (n rows, S columns), y the validation targets, w the combination weights, and G = F.T @ F. The prediction is F @ w. The matrix notation below uses Python-style expressions to avoid relying on Markdown math rendering.

All six problems are solved in the convention `0.5 * w.T @ H @ w + q.T @ w`, subject to sum(w) = 1. Four also impose w >= 0.

### Mean–variance methods (ESWA)

Construct the elementwise squared error matrix E, its column mean mu and its sample covariance Sigma.

```text
E[n,s] = (F[n,s] - y[n])**2
mu     = mean(E, axis=0)
Sigma  = cov(E, rowvar=False, ddof=1)

objective = 0.5 * w.T @ Sigma @ w + lambda * mu.T @ w
            + delta * (w.T @ w)

H = Sigma + 2 * delta * I
q = lambda * mu
```

For EMVNSC and EUMV, delta is zero. EDMVNSC and EUDMV include the penalty. Lambda and delta are nonnegative. Eq. (10) is consistent with Eqs. (9) and (17) when read as the quadratic coefficient (0.5 * Sigma + delta * I); under the solver's half-quadratic convention the Hessian is Sigma + 2 * delta * I, as confirmed by Eqs. (19)–(21). Eqs. (11)–(16) likewise give the unregularized solution. Thus the prose about adding delta to the covariance diagonal should be interpreted using the explicit objective and derivative, rather than as an alternative Hessian.

### Global and Diverse Ensemble Methods (Neurocomputing)

```text
f = F @ w
G = F.T @ F

GDEM-NC:
  J = ||y - f||^2 - (lambda / S) * sum_s ||F[:,s] - f||^2
  H = 2 * (1 - lambda) * G
  q = 2 * F.T @ (lambda * mean(F, axis=1) - y)

GDEM-SPC:
  J = ||y - f||^2 + (lambda / S) * sum_s (F[:,s].T @ f)^2
  H = 2 * (G + (lambda / S) * G @ G)
  q = -2 * F.T @ y
```

Both GDEM objectives use the unnormalized squared norms printed in the paper (sums of squares, not averages divided by n). For GDEM-NC, 0 <= lambda <= 1 guarantees convexity. At lambda = 1 the problem becomes linear. GDEM-SPC uses lambda >= 0. The SPC term is the quadratic approximation in Sec. 3.2.2, not the exact squared Pearson coefficient: it uses the supplied predictions without centering or norm division. There is no weight-dependent denominator.

Algorithms 2–3 display quadratic coefficients without the factor of two. This implementation follows the expanded objective functions in the sections, including the factor of two needed by our half-quadratic solver. The prose writes strict positivity, but both algorithms supply zero lower bounds; the implementation follows these bounds and allows zero weights.

### Numerical optimization

The signed-weight methods solve the equality-constrained stationary system in a basis of the sum-zero subspace, equivalent to the paper's closed form for invertible covariance matrices. No explicit matrix inversion is needed. A singular or numerically uncertifiable signed problem is rejected rather than silently altered with extra ridge regularization.

For the nonnegative methods, SciPy SLSQP replaces the MATLAB active-set QP solver. A face KKT solve polishes the result. Tangent coefficients are formed from learner differences before computing Gram products to avoid cancellation for nearly identical learners. A projected eigenvalue check plus a scaled simplex optimality gap verify convexity and the numerical solution. The simplex gap bounds the scaled difference from the optimum for a convex objective. The code handles linear and flat simplex problems directly. No additional diversity terms or regularizers are introduced.

## Example dataset and experimental design

The file `data/regression.csv` contains 320 observations, six numerical predictors and a strictly positive continuous target. It is generated by `generate_data.py` from independent uniform predictors, a nonlinear regression function and Gaussian noise using NumPy seed 42. The dataset is synthetic and was created for this implementation; it is not one of the original paper datasets. It can be regenerated locally and redistributed under this repository's MIT license.

The experiment runs nested five-fold cross-validation with fixed shared partitions. Each outer training set is split again inside the inner folds: 75% for base learner training, 25% for weight estimation. Each base learner is fitted on its own independent bootstrap sample of the base training subset. A standard scaler is estimated only on that subset. Targets are not scaled. The held-out inner fold chooses lambda and delta; the outer test fold is not used until prediction.

The two families use their respective experimental base learners:
- ESWA: 10 linear regressions (Sec. 4.3).
- Neurocomputing: linear regression, depth-10 decision tree, 5-nearest-neighbor regression and two ReLU/Adam MLPs with hidden-layer sizes (10,) and (100, 1), alpha 0.0001 and maximum 10,000 iterations (Table 4). The second architecture follows Table 4; the prose instead describes a single 100-unit hidden layer.

The full paper hyperparameter grids are used: ESWA lambda and (when applicable) delta in 10^-3 through 10^3; GDEM-NC lambda in 0, 0.1, ..., 1; GDEM-SPC lambda in 10^-3 through 10^4. Hyperparameters minimize inner RMSPE (ESWA) or RMSE (GDEM). Invalid or uncertified candidates are excluded. The process records the number of valid candidates. All six methods use the same outer folds. The included example uses one repetition, unstratified shuffled folds, and the 75/25 training/aggregation split; these are documented simplifications of the original benchmark designs. Additional repetitions can be run with `python run_experiment.py --repeats 10`. No deep image base learners, original datasets or significance tests across datasets are reproduced.

Metrics are RMSE, RMSPE (fraction, not percentage points), MAPE (percent), and R-squared. Because all example targets are positive, the percentage metrics are defined. The saved standard deviations are descriptive across folds, not confidence intervals.

## Verification

- `tests/test_methods.py` compares the expanded quadratics with independent scalar objectives and tests the signed solutions against the closed form, the constrained solutions against exhaustive active-face enumeration, special cases, bootstrap isolation and end-to-end reproducibility.
- `verify_results.py` reconstructs each saved outer fit, checks its objective against an independent active-face enumeration, recomputes predictions and all metrics, checks test coverage and verifies the descriptive summaries.
- `audit/independent_audit.py` is a second, independently written audit that reconstructs both learner pools and estimates weights without importing the project implementation. Run it with `python audit/independent_audit.py`. The companion `python audit/independent_nested.py` independently replays the nested grid search and compares all selected hyperparameters, candidate counts and inner scores.
- `results/experiment.json` contains the out-of-sample results, selected hyperparameters, weights, numerical diagnostics and predictions for all six methods.
- `results/tests.txt`, `results/verification.txt`, `results/independent_audit.txt` and `results/independent_nested.txt` contain the verification output. Last digits may vary across environments.

This project verifies the proposed optimization formulations and their behavior on one example dataset. It does not claim to reproduce the papers' published benchmark tables.

## License

MIT. See [LICENSE](LICENSE). Please cite the corresponding papers if using these methods in research.
