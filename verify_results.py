"""Reconstruct outer fits, compare scalar objectives with face enumeration,
recompute predictions/metrics, and check complete out-of-sample coverage.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from pystacking.weights import METHODS, SIGNED
from run_experiment import load_data, fit_pools, family, grid
from tests.test_methods import direct, enumerated_solution

ROOT = Path(__file__).parent


def verify(path=ROOT / "results/experiment.json"):
    saved = json.loads(Path(path).read_text())
    X,y = load_data()
    max_prediction_error = 0.
    max_objective_gap = 0.
    expected = []
    for rep in range(saved["repeats"]):
        coverage = {m: np.zeros(len(y), dtype=int) for m in METHODS}
        for fold,(train,test) in enumerate(KFold(5,shuffle=True,random_state=42+rep).split(X)):
            seed = 1000+100*rep+10*fold
            pools = fit_pools(X[train],y[train],seed)
            for m in METHODS:
                expected.append((rep,fold,m))
                matched = [r for r in saved["folds"] if (r["repetition"],r["fold"],r["method"])==(rep,fold,m)]
                assert len(matched)==1
                r=matched[0]
                assert r["seed"]==seed and r["test_indices"]==test.tolist()
                assert (r["lam"],r["delta"]) in grid(m)
                p = pools[family(m)]
                F,t = p.validation_predictions_,p.validation_targets_
                w=np.array(r["weights"])
                assert abs(w.sum()-1)<1e-8
                if m not in SIGNED:
                    assert w.min()>=-1e-10
                best,_=enumerated_solution(F,t,m,r["lam"],r["delta"])
                actual=direct(F,t,w,m,r["lam"],r["delta"])
                relative=abs(actual-best)/max(1.,abs(best),abs(actual))
                max_objective_gap=max(max_objective_gap,relative)
                assert relative<2e-6,(m,fold,actual,best,relative)
                pred=p.predict_members(X[test])@w
                max_prediction_error=max(max_prediction_error,float(np.max(np.abs(pred-np.array(r["prediction"])))))
                np.testing.assert_allclose(pred,r["prediction"],rtol=1e-9,atol=1e-9)
                errors=pred-y[test]
                check=dict(RMSE=np.linalg.norm(errors)/np.sqrt(len(test)),
                           RMSPE=np.linalg.norm(errors/y[test])/np.sqrt(len(test)),
                           MAPE=100*np.abs(errors/y[test]).sum()/len(test),
                           R2=1-errors@errors/((y[test]-y[test].mean())@(y[test]-y[test].mean())))
                for key,val in check.items():
                    np.testing.assert_allclose(val,r["metrics"][key],rtol=1e-9,atol=1e-9)
                coverage[m][test]+=1
        for counts in coverage.values():
            assert np.all(counts==1)
    assert len(expected)==len(saved["folds"])
    for m in METHODS:
        for metric, stats in saved["summary"][m].items():
            values=[r["metrics"][metric] for r in saved["folds"] if r["method"]==m]
            np.testing.assert_allclose(stats["mean"],np.mean(values))
            np.testing.assert_allclose(stats["std"],np.std(values,ddof=1))
    print(f"Verified {len(expected)} outer fits; all test rows covered once per method/repetition.")
    print(f"Maximum relative scalar-objective gap vs. exhaustive face enumeration: {max_objective_gap:.3e}")
    print(f"Maximum absolute reconstructed prediction difference: {max_prediction_error:.3e}")
    print("All saved metrics and summaries independently recomputed.")


if __name__=="__main__":
    verify()
