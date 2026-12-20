"""Proxy SVAR (external-instrument VAR) helpers for notebook 07.

Identification as in Stock & Watson (2012, 2018) and Mertens & Ravn (2013): an instrument z_t that is correlated
with the monetary policy shock and uncorrelated with all other structural shocks identifies the shock's impact
vector up to scale, b ∝ E[u_t z_t]. The scale is fixed by letting the policy rate rise by `size` on impact.

Months without an instrument value enter as z_t = 0, so they drop out of the cross-products: this equals
estimating E[u_t z_t] on the months where the instrument is observed, and lets the moving-block bootstrap of
Jentsch & Lunsford (2019) resample residuals and instrument together over the whole VAR sample.
"""
import numpy as np
import pandas as pd

import var_tools as vt


def align_instrument(z, index):
    """The instrument on the VAR residuals' dates (a PeriodIndex): values with 0 where it is not observed,
    and a boolean mask of the months where it is observed (an observed 0, a month without a meeting, counts)."""
    z = pd.Series(z, dtype=float).copy()
    z.index = pd.PeriodIndex(z.index, freq="M")
    z = z.reindex(index)
    return z.fillna(0.0).values, z.notna().values


def impact_vector(U, z, policy=-1, size=0.25):
    """Impact responses to the instrumented shock, scaled so that variable `policy` moves by `size`."""
    c = U.T @ z
    return c / c[policy] * size


def first_stage(u_policy, z, observed):
    """Regression of the policy-rate residual on the instrument, on the months where it is observed.
    Returns n, coefficient, conventional F and heteroskedasticity-robust (HC1) F."""
    m = np.asarray(observed, bool)
    y, x = u_policy[m], z[m]
    X = np.column_stack([np.ones(m.sum()), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    V = XtXi * (e @ e) / (n - k)
    Vr = XtXi @ (X.T * e ** 2) @ X @ XtXi * n / (n - k)
    return dict(n=int(n), coef=beta[1], F=beta[1] ** 2 / V[1, 1], F_robust=beta[1] ** 2 / Vr[1, 1])


def irf_proxy(Y, p, z, H, policy=-1, size=0.25):
    """Point estimate: OLS VAR(p) on Y, impact vector from the instrument, responses (H+1) x n.
    `z` must be aligned to the residuals (length T - p), e.g. with align_instrument."""
    B, U, _ = vt.fit_var(Y, p)
    b = impact_vector(U, z, policy, size)
    return vt.ma_coefficients(B, Y.shape[1], p, H) @ b, B, U, b


def mbb_irf(Y, p, z, H, policy=-1, size=0.25, reps=1000, block=None, seed=0):
    """Moving-block bootstrap of Jentsch & Lunsford (2019): blocks of (residual, instrument) pairs are drawn
    jointly, residuals centred by their position in the block, and the VAR is rebuilt recursively from the first p
    observations. Returns the draws (reps x (H+1) x n) and the block length used."""
    Y = np.asarray(Y, dtype=float)
    T, n = Y.shape
    B, U, _ = vt.fit_var(Y, p)
    Te = len(U)
    ell = block or int(round(5.03 * Te ** 0.25))
    nblocks = int(np.ceil(Te / ell))
    starts_all = np.arange(Te - ell + 1)
    # centring: position s in a block is centred by the mean of U[s + j], j = 0..Te - ell. The instrument is
    # not centred, so that months without it stay at exactly 0 (the surprises have mean close to zero).
    cU = np.array([U[s:s + Te - ell + 1].mean(0) for s in range(ell)])
    rng = np.random.default_rng(seed)
    draws = np.empty((reps, H + 1, n))
    for r in range(reps):
        st = rng.choice(starts_all, nblocks)
        idx = (st[:, None] + np.arange(ell)).ravel()[:Te]
        pos = np.tile(np.arange(ell), nblocks)[:Te]
        Ub = U[idx] - cU[pos]
        zb = z[idx]
        Yb = Y.copy()
        for t in range(p, T):
            x = np.concatenate([np.ones(1)] + [Yb[t - j] for j in range(1, p + 1)])
            Yb[t] = x @ B + Ub[t - p]
        Bb, Ubb, _ = vt.fit_var(Yb, p)
        bb = impact_vector(Ubb, zb, policy, size)
        draws[r] = vt.ma_coefficients(Bb, n, p, H) @ bb
    return draws, ell
