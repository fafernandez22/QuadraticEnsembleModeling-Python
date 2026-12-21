"""One-dataset nested CV. All weights are fitted on held-out training rows."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from pystacking.ensemble import BootstrapPool
from pystacking.weights import METHODS, MV, DIVERSIFIED, estimate_weights

ROOT = Path(__file__).parent


def load_data():
    data = np.loadtxt(ROOT / "data/regression.csv", delimiter=",", skiprows=1)
    return data[:, :-1], data[:, -1]


def grid(method):
    if method == "GDEM-NC":
        return [(float(lam), 0.) for lam in np.linspace(0, 1, 11)]
    if method == "GDEM-SPC":
        return [(10.**p, 0.) for p in range(-3, 5)]
    return [(10.**p, 10.**d if method in DIVERSIFIED else 0.)
            for p in range(-3, 4)
            for d in (range(-3, 4) if method in DIVERSIFIED else [0])]


def metrics(y, pred):
    err = pred-y
    return {"RMSE": float(np.sqrt(np.mean(err**2))),
            "RMSPE": float(np.sqrt(np.mean((err/y)**2))),
            "MAPE": float(100*np.mean(np.abs(err/y))),
            "R2": float(1 - np.sum(err**2)/np.sum((y-y.mean())**2))}


def fit_pools(X, y, seed):
    return {family: BootstrapPool(family, seed).fit(X, y)
            for family in ("EMVNSC", "GDEM-NC")}


def family(method):
    return "EMVNSC" if method in MV else "GDEM-NC"


def run(repeats=1):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    X, y = load_data()
    rows = []
    for rep in range(repeats):
        outer = KFold(5, shuffle=True, random_state=42+rep)
        for fold, (train, test) in enumerate(outer.split(X)):
            seed = 1000 + 100*rep + 10*fold
            scores = {m: {p: [] for p in grid(m)} for m in METHODS}
            inner = KFold(5, shuffle=True, random_state=seed)
            for k, (it, iv) in enumerate(inner.split(train)):
                t, v = train[it], train[iv]
                pools = fit_pools(X[t], y[t], seed+k+1)
                preds = {f: p.predict_members(X[v]) for f,p in pools.items()}
                for m in METHODS:
                    p = pools[family(m)]
                    for params, errors in scores[m].items():
                        try:
                            w, _ = estimate_weights(p.validation_predictions_, p.validation_targets_, m, *params)
                        except (ValueError, RuntimeError, np.linalg.LinAlgError):
                            errors.append(float("inf"))
                            continue
                        err = preds[family(m)] @ w - y[v]
                        errors.append(float(np.sqrt(np.mean((err/y[v])**2 if m in MV else err**2))))
            pools = fit_pools(X[train], y[train], seed)
            for m in METHODS:
                ranked = sorted((float(np.mean(es)), params) for params, es in scores[m].items()
                                if len(es) == 5 and np.isfinite(es).all())
                p = pools[family(m)]
                for score, params in ranked:
                    try:
                        w, diagnostics = estimate_weights(p.validation_predictions_, p.validation_targets_, m, *params)
                        break
                    except (ValueError, RuntimeError, np.linalg.LinAlgError):
                        continue
                else:
                    raise RuntimeError(f"No valid candidate for {m} fold {fold}")
                pred = p.predict_members(X[test]) @ w
                rows.append(dict(repetition=rep, fold=fold, method=m, seed=seed,
                                 lam=params[0], delta=params[1], inner_score=score,
                                 valid_candidates=len(ranked), total_candidates=len(scores[m]),
                                 weights=w.tolist(), diagnostics=diagnostics,
                                 test_indices=test.tolist(), prediction=pred.tolist(),
                                 metrics=metrics(y[test], pred)))
            print(f"Repetition {rep+1}, fold {fold+1}: six methods completed", flush=True)
    summary = {m: {key: {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
                   for key in ("RMSE", "RMSPE", "MAPE", "R2")
                   for vals in [[r["metrics"][key] for r in rows if r["method"] == m]]}
               for m in METHODS}
    return {"repeats": repeats, "outer_folds": 5, "inner_folds": 5,
            "summary": summary, "folds": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results/experiment.json")
    args = parser.parse_args()
    res = run(args.repeats)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
