"""Combination weights for the six regression methods in the two papers."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize

METHODS = ("EMVNSC", "EDMVNSC", "EUMV", "EUDMV", "GDEM-NC", "GDEM-SPC")
MV = METHODS[:4]
DIVERSIFIED = ("EDMVNSC", "EUDMV")
SIGNED = ("EUMV", "EUDMV")


@dataclass(frozen=True)
class Quadratic:
    """Minimize 0.5*w.T@H@w + q.T@w, sum(w)=1; optionally w>=0."""
    H: np.ndarray
    q: np.ndarray
    nonnegative: bool
    # Stable tangent coefficients formed directly from learner differences.
    Z: np.ndarray
    tangent_H: np.ndarray
    tangent_gradient: np.ndarray

    def value(self, w):
        return float(0.5 * w @ self.H @ w + self.q @ w)


def quadratic(F, y, method, lam, delta=0.0):
    """F contains validation predictions (samples x learners), y the targets."""
    F, y = np.asarray(F, float), np.asarray(y, float)
    if F.ndim != 2 or y.shape != (F.shape[0],) or min(F.shape) < 2:
        raise ValueError("Need >=2 validation rows and learners; y is one-dimensional")
    if not np.isfinite(F).all() or not np.isfinite(y).all():
        raise ValueError("Validation predictions and targets must be finite")
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if not np.isfinite([lam, delta]).all() or lam < 0 or delta < 0:
        raise ValueError("Hyperparameters must be finite and nonnegative")
    if method not in DIVERSIFIED and delta != 0:
        raise ValueError("delta applies only to EDMVNSC and EUDMV")
    s = F.shape[1]
    Z = null_space(np.ones((1, s)))
    if method in MV:
        # ESWA Sec. 3.2, equations (8), (9), (11), (17)-(21).
        E = (F - y[:, None]) ** 2
        mu = E.mean(axis=0)
        H = np.cov(E, rowvar=False, ddof=1) + 2 * delta * np.eye(F.shape[1])
        q = lam * mu
        D = (E - E[:, [-1]]) @ Z
        centered = D - D.mean(axis=0)
        e_mean = E.mean(axis=1)
        Hr = centered.T @ centered / (len(E)-1) + 2 * delta * np.eye(s-1)
        gr = centered.T @ (e_mean - e_mean.mean()) / (len(E)-1) + lam * D.mean(axis=0)
    else:
        G = F.T @ F
        D = (F - F[:, [-1]]) @ Z
        mean_f = F.mean(axis=1)
        if method == "GDEM-NC":
            if lam > 1:
                raise ValueError("GDEM-NC requires 0 <= lambda <= 1")
            # Neurocomputing Sec. 3.2.1: expansion of the stated objective.
            H = 2 * (1 - lam) * G
            q = 2 * F.T @ (lam * mean_f - y)
            Hr = 2 * (1 - lam) * (D.T @ D)
            gr = 2 * D.T @ (mean_f-y)
        else:
            # Sec. 3.2.2: squared inner-product surrogate, not exact Pearson.
            H = 2 * (G + (lam / F.shape[1]) * (G @ G))
            q = -2 * F.T @ y
            C = F.T @ D
            Hr = 2 * (D.T @ D + (lam / s) * (C.T @ C))
            gr = 2 * (D.T @ (mean_f-y) + (lam / s) * C.T @ (F.T @ mean_f))
    if not all(np.isfinite(a).all() for a in (H, q, Hr, gr)):
        raise ValueError("Nonfinite quadratic coefficients")
    return Quadratic((H + H.T) / 2, q, method not in SIGNED, Z, (Hr+Hr.T)/2, gr)


def solve(problem):
    """Solve the stated convex QP; return weights and numerical certificate.

    Work on the sum-to-one hyperplane to remove constant objective terms.
    KKT residuals are relative to the projected coefficient scale.
    """
    H, q = problem.H, problem.q
    s = len(q)
    u = np.full(s, 1 / s)
    # Stable projected coefficients: forming differences before the Gram
    # products avoids loss of tiny curvature for nearly identical learners.
    Z, Hr, gr = problem.Z, problem.tangent_H, problem.tangent_gradient
    scale = max(float(np.max(np.abs(Hr))), float(np.max(np.abs(gr))), np.finfo(float).tiny)
    Hr, gr = Hr / scale, gr / scale
    eig = np.linalg.eigvalsh(Hr)
    # Account for rounding of the full Gram matrix when testing convexity.
    if eig[0] < -1e-8:
        raise ValueError("Quadratic is not convex on the equality hyperplane")
    h, g = Z @ Hr @ Z.T, Z @ gr
    if not problem.nonnegative:
        # Equivalent to ESWA's Lagrange multiplier formula, no inverse.
        if eig[0] <= 1e-12 * max(1.0, eig[-1]):
            raise ValueError("Signed problem has no numerically certified unique minimum")
        w = u - Z @ np.linalg.solve(Hr, gr)
        solver = "equality"
    elif np.max(np.abs(h)) <= 1e-14:
        w = np.zeros(s)
        w[np.argmin(g)] = 1.0
        if np.max(np.abs(g)) <= 1e-14:
            w = u.copy()
        solver = "linear"
    else:
        opt = minimize(lambda v: 0.5 * v @ h @ v + g @ v, u,
                       jac=lambda v: h @ v + g, method="SLSQP",
                       bounds=[(0., 1.)] * s,
                       constraints=[{"type": "eq", "fun": lambda v: v.sum()-1,
                                     "jac": lambda v: np.ones(s)}],
                       options={"ftol": 1e-13, "maxiter": 1000})
        if not opt.success:
            raise RuntimeError(f"QP failed: {opt.message}")
        w = np.maximum(opt.x, 0)
        w /= w.sum()
        # Polish on the active face by solving its equality KKT system.
        active = np.flatnonzero(w > 1e-9)
        k = len(active)
        K = np.block([[h[np.ix_(active, active)], np.ones((k, 1))],
                      [np.ones((1, k)), np.zeros((1, 1))]])
        rhs = np.r_[-g[active], 1.]
        candidate = np.linalg.lstsq(K, rhs, rcond=None)[0][:k]
        if candidate.min() >= -1e-10:
            trial = np.zeros(s)
            trial[active] = np.maximum(candidate, 0)
            trial /= trial.sum()
            if (0.5 * trial @ h @ trial + g @ trial <=
                    0.5 * w @ h @ w + g @ w + 1e-12):
                w = trial
        solver = "SLSQP+face"
    grad = h @ w + g
    # Frank-Wolfe gap upper-bounds suboptimality on a convex simplex.
    residual = float(grad @ w - grad.min()) if problem.nonnegative else float(np.max(np.abs(Z.T @ grad)))
    if (not np.isfinite(w).all() or not np.isfinite(residual) or
            abs(w.sum()-1) > 1e-8 or residual > 2e-7 or
            (problem.nonnegative and w.min() < -1e-10)):
        raise RuntimeError(f"Uncertified QP solution: residual={residual:.3g}")
    return w, {"objective": problem.value(w), "scale": scale,
               "min_tangent_eigenvalue_scaled": float(eig[0]),
               "optimality_residual_scaled": max(0., residual),
               "sum_error": float(abs(w.sum()-1)),
               "min_weight": float(w.min()), "solver": solver}


def estimate_weights(F, y, method, lam, delta=0.0):
    return solve(quadratic(F, y, method, lam, delta))
