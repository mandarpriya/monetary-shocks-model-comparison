"""VAR tools shared by the comparison notebooks.

Everything is plain numpy so that each step can be read and checked:
  lag_matrix      regressors [1, y_{t-1}, ..., y_{t-p}] and targets y_t
  fit_var         OLS, equation by equation
  lag_selection   AIC / BIC / HQ on a common estimation sample
  companion       companion matrix and its largest eigenvalue (stability)
  ma_coefficients Psi_h of the moving-average representation
  irf_cholesky    responses to a recursive (Cholesky) shock, scaled to a given impact
  bootstrap_irf   residual bootstrap (recursive design) of any responses function
  bias_correct, kilian_bootstrap_irf
                  Kilian's (1998) bias-corrected "bootstrap-after-bootstrap"
"""
import numpy as np
import pandas as pd


def lag_matrix(Y, p, const=True):
    """Regressors X (rows t = p..T-1: [1, y_{t-1}, ..., y_{t-p}]) and targets Y_t, for a T x n array Y."""
    Y = np.asarray(Y, dtype=float)
    T = len(Y)
    lags = [Y[p - j:T - j] for j in range(1, p + 1)]
    X = np.hstack(([np.ones((T - p, 1))] if const else []) + lags)
    return X, Y[p:]


def fit_var(Y, p, const=True):
    """OLS VAR(p). Returns B ((const + n p) x n), residuals E, residual covariance Sigma (dof-corrected)."""
    X, Yt = lag_matrix(Y, p, const)
    B, *_ = np.linalg.lstsq(X, Yt, rcond=None)
    E = Yt - X @ B
    Sigma = E.T @ E / (len(Yt) - X.shape[1])
    return B, E, Sigma


def lag_selection(Y, pmax, const=True):
    """AIC, BIC and HQ for p = 1..pmax, all estimated on the same sample (the first pmax observations dropped)."""
    Y = np.asarray(Y, dtype=float)
    n = Y.shape[1]
    rows = {}
    for p in range(1, pmax + 1):
        X, Yt = lag_matrix(Y[pmax - p:], p, const)
        B, *_ = np.linalg.lstsq(X, Yt, rcond=None)
        E = Yt - X @ B
        T = len(Yt)
        logdet = np.linalg.slogdet(E.T @ E / T)[1]
        k = n * X.shape[1]
        rows[p] = {"AIC": logdet + 2 * k / T, "BIC": logdet + np.log(T) * k / T,
                   "HQ": logdet + 2 * np.log(np.log(T)) * k / T}
    return pd.DataFrame(rows).T.rename_axis("p")


def companion(B, n, p, const=True):
    """Companion matrix of the VAR and the modulus of its largest eigenvalue (< 1: stable)."""
    A = B[int(const):].T                       # n x (n p): [A_1, ..., A_p]
    C = np.zeros((n * p, n * p))
    C[:n] = A
    C[n:, :-n] = np.eye(n * (p - 1))
    return C, float(np.abs(np.linalg.eigvals(C)).max())


def ma_coefficients(B, n, p, H, const=True):
    """Psi_0 = I, Psi_h = sum_{j=1..min(h,p)} A_j Psi_{h-j}; returns an (H+1) x n x n array."""
    A = [B[int(const) + j * n: int(const) + (j + 1) * n].T for j in range(p)]
    Psi = [np.eye(n)]
    for h in range(1, H + 1):
        Psi.append(sum(A[j - 1] @ Psi[h - j] for j in range(1, min(h, p) + 1)))
    return np.array(Psi)


def irf_cholesky(B, Sigma, p, H, shock=-1, size=0.25, const=True):
    """Responses (H+1 x n) to the Cholesky shock in variable `shock` (default: the last), scaled so that this
    variable moves by `size` on impact (e.g. 0.25 = 25 bp for a rate in percent)."""
    n = Sigma.shape[0]
    impact = np.linalg.cholesky(Sigma)[:, shock]
    impact = impact * size / impact[shock]
    return ma_coefficients(B, n, p, H, const) @ impact


def _simulate(Y, B, E, p, rng, const=True):
    """One bootstrap sample: the first p observations of Y, then the VAR with coefficients B driven by
    residuals drawn with replacement from E."""
    T = len(Y)
    Eb = E[rng.integers(0, len(E), len(E))]
    Yb = Y.copy()
    for t in range(p, T):
        x = np.concatenate(([np.ones(1)] if const else []) + [Yb[t - j] for j in range(1, p + 1)])
        Yb[t] = x @ B + Eb[t - p]
    return Yb


def bootstrap_irf(Y, B, E, p, responses, reps=500, seed=0, const=True):
    """Residual bootstrap with a recursive design: resample residuals, rebuild the series from the estimated
    coefficients and the first p observations, re-estimate, and apply `responses(B, Sigma)` to each draw.
    Returns an array reps x (shape of responses)."""
    rng = np.random.default_rng(seed)
    Y = np.asarray(Y, dtype=float)
    draws = []
    for _ in range(reps):
        Bb, _, Sb = fit_var(_simulate(Y, B, E, p, rng, const), p, const)
        draws.append(responses(Bb, Sb))
    return np.array(draws)


def bias_correct(B, bias, n, p, const=True, step=0.01):
    """Kilian (1998): subtract the estimated small-sample bias from the slope coefficients (the constant is left
    as estimated). If the corrected VAR would be unstable, the correction is scaled down by delta = 1, 0.99, ...
    until it is stable; if B itself is not stable, B is returned uncorrected. Returns (corrected B, delta)."""
    if companion(B, n, p, const)[1] >= 1:
        return B, 0.0
    k = int(const)
    delta = 1.0
    while delta > 0:
        Bc = B.copy()
        Bc[k:] = B[k:] - delta * bias
        if companion(Bc, n, p, const)[1] < 1:
            return Bc, delta
        delta = round(delta - step, 10)
    return B, 0.0


def kilian_bootstrap_irf(Y, p, responses, reps1=1000, reps2=500, seed=0, const=True):
    """Kilian's (1998) bootstrap-after-bootstrap.
      Stage 1: bootstrap the OLS VAR reps1 times; bias = mean(bootstrap slope estimates) - OLS slopes.
      Correct the OLS slopes by that bias (bias_correct).
      Stage 2: bootstrap reps2 times from the corrected VAR (its residuals); correct each re-estimated VAR with the
      stage-1 bias and apply `responses(B, Sigma)`.
    Returns dict: point (responses of the corrected VAR), draws (reps2 x ...), B_corrected, delta, bias."""
    rng = np.random.default_rng(seed)
    Y = np.asarray(Y, dtype=float)
    n = Y.shape[1]
    k = int(const)
    B, E, _ = fit_var(Y, p, const)
    slopes = np.array([fit_var(_simulate(Y, B, E, p, rng, const), p, const)[0][k:] for _ in range(reps1)])
    bias = slopes.mean(axis=0) - B[k:]
    Bc, delta = bias_correct(B, bias, n, p, const)
    X, Yt = lag_matrix(Y, p, const)
    Ec = Yt - X @ Bc                                   # residuals of the corrected VAR
    Sc = Ec.T @ Ec / (len(Yt) - X.shape[1])
    draws = []
    for _ in range(reps2):
        Bb, _, Sb = fit_var(_simulate(Y, Bc, Ec, p, rng, const), p, const)
        Bbc, _ = bias_correct(Bb, bias, n, p, const)
        draws.append(responses(Bbc, Sb))
    return dict(point=responses(Bc, Sc), draws=np.array(draws), B_corrected=Bc, delta=delta, bias=bias)
