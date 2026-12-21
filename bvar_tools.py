"""Bayesian VAR with a Minnesota-type Normal-inverse-Wishart prior, implemented with dummy observations
(Banbura, Giannone & Reichlin 2010), shrinkage chosen by the marginal likelihood (Giannone, Lenza & Primiceri 2015).

Model:  Y = X B + U,  rows of U ~ N(0, Sigma),  X = [1, y_{t-1}, ..., y_{t-p}].
Prior:  |Sigma|^{-(n+1)/2} times the likelihood of artificial observations (Yd, Xd) that say:
  * Minnesota: each variable is a random walk (own first lag delta_i, all other coefficients 0); the prior standard
    deviation of the lag-l coefficient on variable j in equation i is  lambda * sigma_i / (l * sigma_j)
  * sum of coefficients (tightness tau): if a variable has stayed at its initial level, it is expected to stay there
  * a diffuse prior on the constant
Posterior: Sigma | Y ~ IW(S*, T* - k),  vec(B) | Sigma, Y ~ N(vec(B*), Sigma kron (X*'X*)^{-1}),
  where * marks OLS on the data stacked under the dummies. lambda -> infinity gives back OLS.
"""
import numpy as np
from scipy.special import multigammaln

from var_tools import lag_matrix


def ar1_sigma(Y):
    """Residual standard deviation of a univariate AR(1) with a constant, for each column: the scale sigma_i."""
    Y = np.asarray(Y, dtype=float)
    out = []
    for y in Y.T:
        X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
        e = y[1:] - X @ np.linalg.lstsq(X, y[1:], rcond=None)[0]
        out.append(np.sqrt(e @ e / (len(e) - 2)))
    return np.array(out)


def dummies(Y, p, lam, tau=None, delta=1.0, eps=1e-4):
    """Dummy observations (Yd, Xd) for the Minnesota and sum-of-coefficients priors; X columns are
    [constant, lag 1 (n), ..., lag p (n)]. tau=None drops the sum-of-coefficients prior."""
    Y = np.asarray(Y, dtype=float)
    n = Y.shape[1]
    sig = ar1_sigma(Y)
    dlt = np.full(n, delta, dtype=float) if np.isscalar(delta) else np.asarray(delta, dtype=float)
    k = 1 + n * p
    # Minnesota: prior mean and tightness of the lag coefficients
    Y1 = np.vstack([np.diag(dlt * sig) / lam, np.zeros((n * (p - 1), n))])
    X1 = np.hstack([np.zeros((n * p, 1)), np.kron(np.diag(np.arange(1, p + 1)), np.diag(sig)) / lam])
    # prior on Sigma (n rows) and a diffuse prior on the constant (1 row)
    Y2 = np.vstack([np.diag(sig), np.zeros((1, n))])
    X2 = np.zeros((n + 1, k)); X2[-1, 0] = eps
    blocks_Y, blocks_X = [Y1, Y2], [X1, X2]
    if tau is not None:
        mu = Y[:p].mean(axis=0)
        Y3 = np.diag(dlt * mu) / tau
        X3 = np.hstack([np.zeros((n, 1)), np.kron(np.ones((1, p)), np.diag(dlt * mu)) / tau])
        blocks_Y.append(Y3); blocks_X.append(X3)
    return np.vstack(blocks_Y), np.vstack(blocks_X)


def _log_c(Ys, Xs):
    """log of the integral of the Gaussian likelihood of (Ys, Xs) times |Sigma|^{-(n+1)/2} over B and Sigma."""
    T, n = Ys.shape
    k = Xs.shape[1]
    XtX = Xs.T @ Xs
    Bh = np.linalg.solve(XtX, Xs.T @ Ys)
    S = (Ys - Xs @ Bh).T @ (Ys - Xs @ Bh)
    v = T - k
    # On macOS numpy's Accelerate backend can raise spurious floating-point warnings in slogdet; they are
    # silenced here, and a result that is genuinely not finite is caught in choose_lambda instead.
    with np.errstate(all="ignore"):
        logdet_X = np.linalg.slogdet(XtX)[1]
        logdet_S = np.linalg.slogdet(S)[1]
    return (-n * v / 2 * np.log(np.pi) + multigammaln(v / 2, n) - n / 2 * logdet_X - v / 2 * logdet_S)


def fit_bvar(Y, p, lam, tau="10lam", delta=1.0):
    """Posterior of the BVAR. tau='10lam' (default, as in Banbura et al. 2010) sets tau = 10 * lambda; tau=None
    drops the sum-of-coefficients prior. Returns dict with B (posterior mean), S, dof, XtX_inv, log marginal
    likelihood, and the data parts."""
    Y = np.asarray(Y, dtype=float)
    tau_v = 10 * lam if tau == "10lam" else tau
    Yd, Xd = dummies(Y, p, lam, tau_v, delta)
    X, Yt = lag_matrix(Y, p, const=True)
    Xs, Ys = np.vstack([X, Xd]), np.vstack([Yt, Yd])
    XtX = Xs.T @ Xs
    B = np.linalg.solve(XtX, Xs.T @ Ys)
    S = (Ys - Xs @ B).T @ (Ys - Xs @ B)
    dof = Ys.shape[0] - Xs.shape[1]
    log_ml = _log_c(Ys, Xs) - _log_c(Yd, Xd)
    return dict(B=B, S=S, dof=dof, XtX_inv=np.linalg.inv(XtX), log_ml=log_ml, lam=lam, tau=tau_v, p=p,
                Sigma_mean=S / (dof - Y.shape[1] - 1))


def choose_lambda(Y, p, grid=None, **kw):
    """Log marginal likelihood over a grid of lambda; returns (best lambda, Series of log ML)."""
    import pandas as pd
    grid = np.round(np.exp(np.linspace(np.log(0.02), np.log(2.0), 41)), 4) if grid is None else grid
    ml = pd.Series({lam: fit_bvar(Y, p, lam, **kw)["log_ml"] for lam in grid}, name="log ML")
    bad = ~np.isfinite(ml.values)
    if bad.all():
        raise ValueError("log marginal likelihood is not finite for any lambda in the grid")
    if bad.any():
        print(f"choose_lambda: log ML not finite for lambda = {ml.index[bad].tolist()}; those values are skipped")
    ml[bad] = np.nan
    return float(ml.idxmax()), ml


def posterior_draws(post, n_draws=1000, seed=0):
    """Draws (B, Sigma) from the posterior: Sigma ~ IW(S, dof), B = B* + chol(XtX^-1) Z chol(Sigma)'."""
    rng = np.random.default_rng(seed)
    S, dof, B = post["S"], post["dof"], post["B"]
    k, n = B.shape
    L_x = np.linalg.cholesky(post["XtX_inv"])
    S_inv_chol = np.linalg.cholesky(np.linalg.inv(S))
    for _ in range(n_draws):
        W = S_inv_chol @ rng.standard_normal((n, dof))      # Wishart(S^-1, dof) = W W'
        Sigma = np.linalg.inv(W @ W.T)
        Bd = B + L_x @ rng.standard_normal((k, n)) @ np.linalg.cholesky(Sigma).T
        yield Bd, Sigma
