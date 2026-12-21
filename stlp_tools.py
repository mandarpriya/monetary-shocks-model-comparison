"""Smooth-transition local projections (Tenreyro & Thwaites 2016, "Pushing on a string") in Python.

A port of their MATLAB code (AEJ: Macroeconomics 2016, replication package, BSD licence):

  tt_load / tt_shocks / tt_state   rebuild their data, Romer & Romer shocks and state variable
  stlp                             the local projections, linear and state-dependent (their stlpm.m)
  stlp_sign                        positive vs negative shocks (their stlpm2.m)
  dk_cov                           Driscoll-Kraay covariance (their NeweyWestDK.m)
  stlp_dk                          delta-method standard errors of the scaled responses (their stlpm_inference.m)
  block_bootstrap                  their moving-block bootstrap (block_bootstrap.m)
  smooth / cumulate                the 3-period centred moving average and the cumulated responses

Conventions as in their code: in the state-dependent model every regressor except the trend is split into
F(z_t) x and (1 - F(z_t)) x, where F is the probability of an expansion ("boom", column 0) and 1 - F of a
recession (column 1). Responses are scaled so that the policy rate moves by `size` on impact in each state.
"""
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- their data
def tt_load(path):
    """Read data.xlsx of the replication package. Returns dict with lhs (DataFrame, 254 quarters from 1947Q1,
    index = fractional year), ffr (array), romer (DataFrame of 351 FOMC meetings), shocks_sheet, state_sheet."""
    path = Path(path)
    lhs = pd.read_excel(path, sheet_name="LHS", na_values=["NaN"])
    dates = lhs.pop("DATES").values
    lhs.index = dates
    ffr = pd.read_excel(path, sheet_name="Policy", na_values=["NaN"])["FFR"].astype(float).values
    romer = pd.read_excel(path, sheet_name="romer", usecols="A:U", nrows=351)
    shocks = pd.read_excel(path, sheet_name="Shocks", header=None, skiprows=1, na_values=["NaN"]).astype(float)
    state = pd.read_excel(path, sheet_name="state", na_values=["NaN"])["M"].astype(float).values
    return dict(lhs=lhs.astype(float), ffr=ffr, romer=romer, shocks_sheet=shocks.values, state_sheet=state, dates=dates)


def quarter_ends(fracyears):
    """Last day of each quarter for dates written as fractional years (1969.0 = 1969Q1)."""
    out = []
    for d in fracyears:
        y = int(np.floor(d)); m = int(round(3 + 12 * (d - y)))
        out.append(pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0))
    return pd.DatetimeIndex(out)


def tt_state(growth_source, start, end, maband=7, percentile=20, theta=3.0, shift=0):
    """Their state variable: trailing `maband`-period moving average of the first difference of
    `growth_source` (log GDP), on rows start..end (0-based, inclusive), centred at its `percentile`-th percentile,
    scaled to unit standard deviation; F = exp(theta z) / (1 + exp(theta z)) is the expansion probability."""
    x = np.asarray(growth_source, float)
    g = np.concatenate([[0.0], np.diff(x)])
    pma = np.convolve(g, np.ones(maband) / maband)[:len(g)]          # MATLAB filter with zero initial state
    z = pma[start + shift:end + 1 + shift]
    z0 = z - np.percentile(z, percentile, method="hazen")             # MATLAB prctile
    z0 = z0 / z0.std(ddof=1)
    return np.exp(theta * z0) / (1 + np.exp(theta * z0))


def tt_shocks(romer, qends, M):
    """Romer & Romer shocks: residuals of the change in the target rate on [1, its level, Greenbook forecasts
    and revisions] over all 351 meetings, summed to quarters (`qends`). The state-dependent version re-estimates
    the regression with every regressor split by the meeting's quarter state M. Returns (linear, state) shocks
    and the meeting-to-quarter matrix D."""
    meet = pd.to_datetime(romer.iloc[:, 0]).values
    q = qends.values
    qlag = np.concatenate([[np.datetime64("1900-01-01")], q[:-1]])
    D = ((q[:, None] >= meet[None, :]) & (qlag[:, None] < meet[None, :])).astype(float)
    y = romer.iloc[:, 1].astype(float).values
    x = np.column_stack([np.ones(len(y)), romer.iloc[:, 2:20].astype(float).values])
    r = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    Mm = D.T @ M                                          # each meeting gets its quarter's state (0 if none)
    xnl = np.hstack([Mm[:, None] * x, (1 - Mm)[:, None] * x])
    rnl = y - xnl @ np.linalg.lstsq(xnl, y, rcond=None)[0]
    return D @ r, D @ rnl, D


# ---------------------------------------------------------------- local projections
def _ols(X, Y):
    try:
        return np.linalg.solve(X.T @ X, X.T @ Y)
    except np.linalg.LinAlgError:          # e.g. a bootstrap sample without any dummy month: least squares
        return np.linalg.lstsq(X, Y, rcond=None)[0]


def stlp(y, R, E, M, start, end, H, E_state=None, trend=True, exog=None, size=1.0, lags=1):
    """Local projections of y (outcome) and R (policy rate) on the shock, linear and state-dependent, exactly as
    their stlpm.m with `lags` lags of y and of R (their baseline: 1). Arrays y, R are on the full time line; E, M, E_state, exog on the
    sample rows start..end (0-based, inclusive). E_state (default E) is the shock used in the policy-rate
    state regression (their non-linearly identified shock). exog: extra regressors, not split (e.g. dummies).

    Returns dict with raw coefficients (lin: H+1; nl: (H+1) x 2, column 0 expansion, 1 recession) for y and R,
    the design matrices and residuals, and responses scaled so that R moves by `size` on impact:
      scaled_lin, scaled_nl (intended scaling: each state by its own impact on R),
      scaled_nl_code (recession column divided by the policy-rate coefficient that their stlpm.m uses,
      betaRNL(2) = expansion state at h = 1, for comparison with their figures)."""
    y, R = np.asarray(y, float), np.asarray(R, float)
    T = end - start + 1
    rows = np.arange(start, end + 1)
    E = np.asarray(E, float); M = np.asarray(M, float)
    Es = E if E_state is None else np.asarray(E_state, float)
    Xe = np.zeros((T, 0)) if exog is None else np.asarray(exog, float).reshape(T, -1)
    tr = np.arange(1, T + 1, dtype=float)[:, None] if trend else np.zeros((T, 0))
    one = np.ones((T, 1))
    split = lambda Z: np.hstack([M[:, None] * Z, (1 - M)[:, None] * Z])
    Rl = np.column_stack([R[rows - l] for l in range(1, lags + 1)])
    yl = np.column_stack([y[rows - l] for l in range(1, lags + 1)])
    # policy rate
    XR = np.hstack([tr, one, Rl, E[:, None], Xe])
    XRNL = np.hstack([tr, split(np.hstack([one, Rl, Es[:, None]])), Xe])
    # outcome
    X = np.hstack([tr, yl, one, Rl, E[:, None], Xe])
    XNL = np.hstack([tr, split(np.hstack([yl, one, Rl, E[:, None]])), Xe])
    YH = np.column_stack([y[rows + h] for h in range(H + 1)])
    RH = np.column_stack([R[rows + h] for h in range(H + 1)])
    kt, ke = tr.shape[1], Xe.shape[1]
    L = lags                                                   # shock positions in XR, XRNL, X, XNL
    iR, iRb, iRr = kt + 1 + L, kt + 1 + L, kt + 1 + L + (L + 2)
    iX, iXb, iXr = kt + 1 + 2 * L, kt + 1 + 2 * L, kt + 1 + 2 * L + (2 * L + 2)
    bR, bRNL, bY, bYNL = _ols(XR, RH), _ols(XRNL, RH), _ols(X, YH), _ols(XNL, YH)
    betaR, betaRNL = bR[iR], np.column_stack([bRNL[iRb], bRNL[iRr]])
    beta, betaNL = bY[iX], np.column_stack([bYNL[iXb], bYNL[iXr]])
    out = dict(betaR=betaR, betaRNL=betaRNL, beta=beta, betaNL=betaNL,
               X=X, XR=XR, XNL=XNL, XRNL=XRNL, YH=YH, RH=RH,
               res=YH - X @ bY, resR=RH - XR @ bR, resNL=YH - XNL @ bYNL, resRNL=RH - XRNL @ bRNL,
               idx=dict(X=iX, XR=iR, XNLb=iXb, XNLr=iXr, XRNLb=iRb, XRNLr=iRr), size=size)
    out["scaled_lin"] = size * beta / betaR[0]
    out["scaled_R_lin"] = size * betaR / betaR[0]
    out["scaled_nl"] = size * betaNL / betaRNL[0]
    out["scaled_R_nl"] = size * betaRNL / betaRNL[0]
    out["scaled_nl_code"] = size * np.column_stack([betaNL[:, 0] / betaRNL[0, 0], betaNL[:, 1] / betaRNL[1, 0]])
    return out


def stlp_sign(y, R, E, start, end, H, trend=True, size=1.0, lags=1, exog=None):
    """Their stlpm2.m: linear projections with the shock split into its positive (tightening) and negative
    (easing) parts, each scaled by its own impact on R. Returns scaled responses (H+1) x 2 for y and R, column 0
    tightening, 1 easing; both are per `size` increase of R, so with symmetric effects the columns are equal."""
    y, R = np.asarray(y, float), np.asarray(R, float)
    T = end - start + 1
    rows = np.arange(start, end + 1)
    E = np.asarray(E, float)
    tr = np.arange(1, T + 1, dtype=float)[:, None] if trend else np.zeros((T, 0))
    Xe = np.zeros((T, 0)) if exog is None else np.asarray(exog, float).reshape(T, -1)
    Rl = np.column_stack([R[rows - l] for l in range(1, lags + 1)])
    yl = np.column_stack([y[rows - l] for l in range(1, lags + 1)])
    pos, neg = np.maximum(E, 0)[:, None], np.minimum(E, 0)[:, None]
    XR = np.hstack([tr, np.ones((T, 1)), Rl, Xe, pos, neg])
    X = np.hstack([tr, yl, np.ones((T, 1)), Rl, Xe, pos, neg])
    bR = _ols(XR, np.column_stack([R[rows + h] for h in range(H + 1)]))
    bY = _ols(X, np.column_stack([y[rows + h] for h in range(H + 1)]))
    return dict(scaled=size * bY[-2:].T / bR[-2:, 0], scaled_R=size * bR[-2:].T / bR[-2:, 0])


# ---------------------------------------------------------------- inference
def dk_cov(e, X, L):
    """Their NeweyWestDK.m (constant = 0): Driscoll-Kraay covariance of the coefficients of len(e[0]) regressions
    that share the design X (rows N), stacked; Bartlett weights with L lags."""
    e, X = np.asarray(e, float), np.asarray(X, float)
    N, k = X.shape
    Hc = e.shape[1]
    h = np.hstack([e[:, [j]] * X for j in range(Hc)])            # scores, N x k Hc
    Q = h.T @ h
    for l in range(1, L + 1):
        G = h[l:].T @ h[:-l]
        Q += (1 - l / (L + 1)) * (G + G.T)
    Q /= (N - k)
    A = np.kron(np.eye(Hc), np.linalg.inv(X.T @ X))
    return N * A @ Q @ A


def dk_cov_sel(e, X, L, pos):
    """The rows/columns `pos` of dk_cov(e, X, L), computed without forming the full matrix: the scores are first
    projected on the selected coefficients (identical result, much faster for many horizons)."""
    e, X = np.asarray(e, float), np.asarray(X, float)
    N, k = X.shape
    Hc = e.shape[1]
    Ainv = np.linalg.inv(X.T @ X)
    pos = np.asarray(pos)
    blk, col = pos // k, pos % k                                  # horizon block and column of each coefficient
    g = e[:, blk] * (X @ Ainv[:, col])                            # N x p: projected scores
    Q = g.T @ g
    for l in range(1, L + 1):
        G = g[l:].T @ g[:-l]
        Q += (1 - l / (L + 1)) * (G + G.T)
    return N * Q / (N - k)


def _blkdiag(A, B):
    out = np.zeros((A.shape[0] + B.shape[0], A.shape[1] + B.shape[1]))
    out[:A.shape[0], :A.shape[1]] = A
    out[A.shape[0]:, A.shape[1]:] = B
    return out


def stlp_dk(fit, W=None, CI=0.90):
    """Delta-method standard errors of the scaled (or, with W, transformed: smoothed or cumulated) responses, per
    `size` units of the policy rate as set in stlp,
    from the Driscoll-Kraay covariance of the outcome and impact policy-rate coefficients, as in their
    stlpm_inference.m but with the policy-rate coefficients taken at their intended positions. Returns dict
    with lin (coef, se) and nl (coef (H+1)x2, se (H+1)x2, se_diff, t_diff)."""
    from scipy.stats import norm
    H1 = fit["YH"].shape[1]
    sz = fit.get("size", 1.0)
    W = np.eye(H1) if W is None else W
    L = H1
    # linear
    KX, KR = fit["X"].shape[1], fit["XR"].shape[1]
    e = np.vstack([fit["res"], np.repeat(fit["resR"][:, [0]], H1, axis=1)])
    K = KX + KR
    pos = [fit["idx"]["X"] + K * h for h in range(H1)] + [K * (H1 - 1) + KX + fit["idx"]["XR"]]
    Vb = dk_cov_sel(e, _blkdiag(fit["X"], fit["XR"]), L, pos)
    b, r0 = fit["beta"], fit["betaR"][0]
    G = np.hstack([W / r0, -(W @ b)[:, None] / r0 ** 2])
    lin = dict(coef=W @ b / r0, se=np.sqrt(np.diag(G @ Vb @ G.T)))
    # state-dependent
    KN, KRN = fit["XNL"].shape[1], fit["XRNL"].shape[1]
    e = np.vstack([fit["resNL"], np.repeat(fit["resRNL"][:, [0]], H1, axis=1)])
    K = KN + KRN
    last = K * (H1 - 1) + KN
    pos = ([fit["idx"]["XNLb"] + K * h for h in range(H1)] + [fit["idx"]["XNLr"] + K * h for h in range(H1)]
           + [last + fit["idx"]["XRNLb"], last + fit["idx"]["XRNLr"]])
    Vb = dk_cov_sel(e, _blkdiag(fit["XNL"], fit["XRNL"]), L, pos)
    bb, br = fit["betaNL"][:, 0], fit["betaNL"][:, 1]
    rb, rr = fit["betaRNL"][0, 0], fit["betaRNL"][0, 1]
    Z = np.zeros((H1, H1)); z = np.zeros((H1, 1))
    Gb = np.hstack([W / rb, Z, -(W @ bb)[:, None] / rb ** 2, z])
    Gr = np.hstack([Z, W / rr, z, -(W @ br)[:, None] / rr ** 2])
    Gd = Gb - Gr
    se = np.column_stack([np.sqrt(np.diag(Gb @ Vb @ Gb.T)), np.sqrt(np.diag(Gr @ Vb @ Gr.T))])
    coef = np.column_stack([W @ bb / rb, W @ br / rr])
    se_d = np.sqrt(np.diag(Gd @ Vb @ Gd.T))
    c = norm.ppf(1 - (1 - CI) / 2)
    lc, ls = sz * lin["coef"], sz * lin["se"]
    coef, se = sz * coef, sz * se
    return dict(lin=dict(coef=lc, se=ls, lo=lc - c * ls, hi=lc + c * ls),
                nl=dict(coef=coef, se=se, lo=coef - c * se, hi=coef + c * se,
                        diff=coef[:, 0] - coef[:, 1], t_diff=(coef[:, 0] - coef[:, 1]) / (sz * se_d)))


def block_bootstrap(fit, B=10000, block=None, W=None, seed=0):
    """Their block_bootstrap.m: rows of (outcomes at all horizons, regressors) resampled in overlapping blocks
    (default length = number of horizons - 1), linear and state-dependent models re-estimated, responses scaled
    by each draw's own impact on the policy rate. Returns draws: lin (B x H+1), nl (B x H+1 x 2), and the share of
    draws in which the expansion response is below the recession response."""
    rng = np.random.default_rng(seed)
    H1 = fit["YH"].shape[1]
    T = fit["YH"].shape[0]
    ell = block or (H1 - 1)
    nb = int(np.ceil(T / ell))
    W = np.eye(H1) if W is None else W
    i = fit["idx"]
    lin = np.empty((B, H1)); nl = np.empty((B, H1, 2))
    for b in range(B):
        st = rng.integers(0, T - ell + 1, nb)
        rows = (st[:, None] + np.arange(ell)).ravel()
        Y, R0 = fit["YH"][rows], fit["RH"][rows, 0]
        by = _ols(fit["X"][rows], Y)[i["X"]]
        br = _ols(fit["XR"][rows], R0)[i["XR"]]
        bnl = _ols(fit["XNL"][rows], Y)
        brnl = _ols(fit["XRNL"][rows], R0)
        lin[b] = W @ by / br
        nl[b, :, 0] = W @ bnl[i["XNLb"]] / brnl[i["XRNLb"]]
        nl[b, :, 1] = W @ bnl[i["XNLr"]] / brnl[i["XRNLr"]]
    sz = fit.get("size", 1.0)
    lin, nl = sz * lin, sz * nl
    share = (nl[:, :, 0] <= nl[:, :, 1]).mean(0)
    return dict(lin=lin, nl=nl, share_boom_below=share)


# ---------------------------------------------------------------- presentation
def smooth_matrix(H1):
    """Their weight matrix: centred 3-period moving average, end points unchanged."""
    W = np.zeros((H1, H1))
    W[0, 0] = W[-1, -1] = 1
    for h in range(1, H1 - 1):
        W[h, h - 1:h + 2] = 1 / 3
    return W


def cum_matrix(H1):
    return np.tril(np.ones((H1, H1)))
