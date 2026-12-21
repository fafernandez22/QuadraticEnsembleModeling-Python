"""Check objectives, independent optimizers, edge conditions, and data isolation."""
import itertools
import unittest
import numpy as np
from scipy.optimize import minimize
from pystacking import METHODS, StackingRegressor, estimate_weights, quadratic
from pystacking.weights import MV, DIVERSIFIED, SIGNED
from pystacking.ensemble import BootstrapPool, base_learners
from run_experiment import load_data


def direct(F, y, w, method, lam, delta):
    if method in MV:
        # Scalar expression: variation of weighted squared errors.
        e = (F-y[:, None])**2 @ w
        return float(np.var(e, ddof=1)/2 + lam * e.mean() + delta * (w@w))
    f = F@w
    if method == "GDEM-NC":
        return float(np.sum((y-f)**2) - lam*np.mean(np.sum((F-f[:, None])**2, axis=0)))
    return float(np.sum((y-f)**2) + lam*np.mean((F.T@f)**2))


def independent_coefficients(F, y, method, lam, delta):
    """Recover polynomial coefficients solely by evaluating scalar objective."""
    s = F.shape[1]
    eye = np.eye(s)
    f = lambda w: direct(F, y, w, method, lam, delta)
    z = f(np.zeros(s))
    plus = np.array([f(e) for e in eye])
    minus = np.array([f(-e) for e in eye])
    q = (plus-minus)/2
    H = np.diag(plus+minus-2*z)
    for i, j in itertools.combinations(range(s), 2):
        H[i,j] = H[j,i] = f(eye[i]+eye[j])-plus[i]-plus[j]+z
    return H, q


def enumerated_solution(F, y, method, lam, delta):
    """Enumerate all active faces; solve equality KKT on each face."""
    H, q = independent_coefficients(F, y, method, lam, delta)
    s = len(q)
    # Shift to avoid a dominant common gradient; scale for numerical stability.
    scale = max(np.max(np.abs(H)), np.max(np.abs(q)), 1e-30)
    H, q = H/scale, q/scale
    supports = [tuple(range(s))] if method in SIGNED else itertools.chain.from_iterable(
        itertools.combinations(range(s), k) for k in range(1, s+1))
    best = None
    for supp in supports:
        ix = np.array(supp)
        k = len(ix)
        K = np.block([[H[np.ix_(ix, ix)], np.ones((k,1))],
                      [np.ones((1,k)), np.zeros((1,1))]])
        rhs = np.r_[-q[ix], 1.]
        sol = np.linalg.lstsq(K, rhs, rcond=1e-13)[0]
        if np.max(np.abs(K@sol-rhs)) > 1e-8:
            continue
        w = np.zeros(s)
        w[ix] = sol[:k]
        if method not in SIGNED and w.min() < -1e-8:
            continue
        val = direct(F, y, w, method, lam, delta)
        if best is None or val < best[0]:
            best = (val, w)
    if best is None:
        raise AssertionError("No optimum found by enumeration")
    return best


class MethodsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.F = rng.normal(size=(30,4))
        self.y = rng.normal(size=30)

    def test_expanded_polynomials(self):
        rng = np.random.default_rng(123)
        for m in METHODS:
            d = .2 if m in DIVERSIFIED else 0.
            p = quadratic(self.F, self.y, m, .3, d)
            offset = direct(self.F, self.y, np.zeros(4), m, .3, d)
            for w in rng.normal(size=(10,4)):
                with self.subTest(method=m):
                    self.assertAlmostEqual(p.value(w)+offset, direct(self.F,self.y,w,m,.3,d), places=9)

    def test_independent_face_enumeration(self):
        for m in METHODS:
            for lam in ([0., .3, 1.] if m=="GDEM-NC" else [.3, 2.]):
                d = .2 if m in DIVERSIFIED else 0.
                w, diag = estimate_weights(self.F,self.y,m,lam,d)
                best, _ = enumerated_solution(self.F,self.y,m,lam,d)
                with self.subTest(method=m, lam=lam):
                    self.assertAlmostEqual(direct(self.F,self.y,w,m,lam,d), best, places=7)
                    self.assertAlmostEqual(w.sum(), 1.)
                    self.assertLessEqual(diag["optimality_residual_scaled"],2e-7)
                    if m not in SIGNED:
                        self.assertGreaterEqual(w.min(), 0.)

    def test_analytical_signed_weights(self):
        E = (self.F-self.y[:,None])**2
        for m,d in [("EUMV",0.),("EUDMV",.4)]:
            H = np.cov(E,rowvar=False)+2*d*np.eye(4)
            a = np.linalg.solve(H,np.ones(4))
            b = np.linalg.solve(H,.3*E.mean(axis=0))
            expected = (1+b.sum())/a.sum()*a-b
            actual,_ = estimate_weights(self.F,self.y,m,.3,d)
            np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10)

    def test_diversification_limit(self):
        for m in DIVERSIFIED:
            w,_ = estimate_weights(self.F,self.y,m,.3,1e8)
            np.testing.assert_allclose(w,np.ones(4)/4,atol=1e-7)

    def test_nc_linear_endpoint(self):
        w,_ = estimate_weights(self.F,self.y,"GDEM-NC",1.)
        q = 2*self.F.T@(self.F.mean(axis=1)-self.y)
        self.assertAlmostEqual(q@w,q.min(),places=9)

    def test_singular_signed_rejected(self):
        F = np.repeat(self.F[:,:1],4,axis=1)
        with self.assertRaises(ValueError):
            estimate_weights(F,self.y,"EUMV",.1)
        w,_ = estimate_weights(F,self.y,"EUDMV",.1,.2)
        np.testing.assert_allclose(w,np.ones(4)/4,atol=1e-8)

    def test_flat_simplex(self):
        y = np.random.default_rng(0).normal(size=31)
        F = np.tile(y[:,None],(1,3))
        for m in ("EMVNSC","GDEM-NC","GDEM-SPC"):
            w,diag=estimate_weights(F,y,m,0.)
            np.testing.assert_allclose(w,np.ones(3)/3,atol=1e-8)
            self.assertLessEqual(diag["optimality_residual_scaled"],2e-7)

    def test_nearly_identical_learners(self):
        rng=np.random.default_rng(42)
        y=rng.normal(size=31)
        F=y[:,None]+1e-8*rng.normal(size=(31,3))
        for m in ("EMVNSC","GDEM-NC","GDEM-SPC"):
            w,diag=estimate_weights(F,y,m,.1)
            self.assertAlmostEqual(w.sum(),1.)
            self.assertGreaterEqual(w.min(),0.)
            self.assertLessEqual(diag["optimality_residual_scaled"],2e-7)

    def test_failed_refit_preserves_model(self):
        X,y=load_data()
        a=StackingRegressor("EUDMV",.1,.1).fit(X[:240],y[:240])
        before=a.predict(X[240:])
        a.delta=-1
        with self.assertRaises(ValueError):
            a.fit(X[:220],y[:220])
        np.testing.assert_array_equal(before,a.predict(X[240:]))

    def test_invalid_parameters(self):
        for m,l,d in [("GDEM-NC",1.01,0),("GDEM-SPC",-1,0),("EUMV",.1,1),
                      ("EDMVNSC",.1,-.1),("unknown",.1,0)]:
            with self.subTest(method=m), self.assertRaises(ValueError):
                estimate_weights(self.F,self.y,m,l,d)
        with self.assertRaises(ValueError):
            estimate_weights(self.F,np.ones(3),"GDEM-NC",.1)

    def test_bootstrap_no_leakage(self):
        X,y = load_data()
        self.assertEqual(X.shape,(320,6))
        pool = BootstrapPool("EMVNSC").fit(X[:240],y[:240])
        t,v=pool.train_indices_,pool.validation_indices_
        self.assertEqual(len(set(t)&set(v)),0)
        np.testing.assert_allclose(pool.scaler_.mean_,X[t].mean(axis=0))
        for draw in pool.bootstrap_indices_:
            self.assertEqual(len(draw),len(t))
            self.assertTrue(set(draw)<=set(t))
        changed = y[:240].copy()
        changed[v]+=100
        other=BootstrapPool("EMVNSC").fit(X[:240],changed)
        np.testing.assert_array_equal(pool.validation_predictions_,other.validation_predictions_)

    def test_defaults(self):
        self.assertEqual(len(base_learners("EUMV",42)),10)
        b=base_learners("GDEM-SPC",42)
        self.assertEqual(len(b),5)
        self.assertEqual(b[1].max_depth,10)
        self.assertEqual(b[2].hidden_layer_sizes,(10,))
        self.assertEqual(b[3].hidden_layer_sizes,(100,1))
        self.assertEqual(b[4].n_neighbors,5)

    def test_end_to_end_and_reproducibility(self):
        X,y=load_data()
        for m in METHODS:
            with self.subTest(method=m):
                d=.1 if m in DIVERSIFIED else 0.
                a=StackingRegressor(m,.1,d).fit(X[:240],y[:240])
                b=StackingRegressor(m,.1,d).fit(X[:240],y[:240])
                pred=a.predict(X[240:])
                self.assertEqual(pred.shape,(80,))
                self.assertTrue(np.isfinite(pred).all())
                np.testing.assert_allclose(pred,b.predict(X[240:]),rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(pred,a.pool_.predict_members(X[240:])@a.weights_)


if __name__ == "__main__":
    unittest.main()
