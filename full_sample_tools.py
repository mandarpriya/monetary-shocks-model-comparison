"""Full-sample tools (notebook 09): 1959-2026 with the zero lower bound, COVID and the 2025 data gap.

  load_core_cpi / load_gs2 / load_shadow_rate   external series (BLS core CPI, FRED 2-year rate, Wu-Xia)
  build_data                    the seven-variable data set, gaps filled by interpolation and reported
  covid_dummies                 impulse dummies for chosen months
  fit_varx / irf_varx           VAR with exogenous dummies; Cholesky responses
  kilian_varx                   Kilian (1998) bootstrap-after-bootstrap for the VAR with dummies
  fit_bvar_lp / optimise_lp     BVAR with the COVID volatility scaling of Lenza & Primiceri (2022)
  favar_panel                   FAVAR panel with any observed policy rate (here the 1-year rate)
  mbb_proxy_varx                moving-block bootstrap of the proxy SVAR with dummies

The VAR with dummies keeps the coefficient matrix in two parts: B (constant and lags, the shape used by
var_tools, so its companion, responses and bias correction apply unchanged) and Bd (one row per dummy).
"""
from pathlib import Path

import numpy as np
import pandas as pd

import var_tools as vt
import bvar_tools as bt
import favar_tools as ft
import proxy_tools as pt

LEVELS = {"GS1", "GS2", "SHADOW", "FEDFUNDS", "SPREAD"}
COVID_MONTHS = ["2020-03", "2020-04", "2020-05", "2020-06", "2020-07", "2020-08"]


# ---------------------------------------------------------------- external data
def _bls_xlsx(path, series_id):
    """Monthly values of one series from a BLS 'Original Data Value' xlsx download (rows: id, year, Mxx, value)."""
    raw = pd.read_excel(path, header=None)
    rows = raw[raw[0] == series_id]
    rows = rows[rows[2].astype(str).str.match(r"M(0[1-9]|1[0-2])$")]
    idx = pd.PeriodIndex([f"{int(y)}-{p[1:]}" for y, p in zip(rows[1], rows[2])], freq="M")
    return pd.Series(pd.to_numeric(rows[3], errors="coerce").values, index=idx)


def load_core_cpi(data_dir):
    """BLS CUSR0000SA0L1E: CPI-U all items less food and energy, seasonally adjusted (CPI_Data.xlsx)."""
    return _bls_xlsx(Path(data_dir) / "CPI_Data.xlsx", "CUSR0000SA0L1E").rename("CORE")


def load_gs2(data_dir):
    d = pd.read_csv(Path(data_dir) / "GS2.csv")
    return pd.Series(d["GS2"].values, index=pd.PeriodIndex(d["observation_date"], freq="M"), name="GS2")


def load_shadow_rate(data_dir, ffr):
    """Wu-Xia shadow rate spliced with the funds rate: the shadow rate in the zero-bound months (2009-01 to
    2015-11 and 2020-04 to 2022-02), the monthly funds rate `ffr` in all other months (Wu & Xia 2016)."""
    d = pd.read_excel(Path(data_dir) / "WuXiaShadowRate.xlsx", header=0)
    d = d[pd.to_datetime(d.iloc[:, 0], errors="coerce").notna()]
    wx = pd.Series(pd.to_numeric(d.iloc[:, 2], errors="coerce").values,
                   index=pd.PeriodIndex(pd.to_datetime(d.iloc[:, 0]), freq="M"))
    zlb = pd.period_range("2009-01", "2015-11", freq="M").append(pd.period_range("2020-04", "2022-02", freq="M"))
    out = ffr.copy().astype(float)
    out.loc[out.index.isin(zlb)] = wx.reindex(out.index[out.index.isin(zlb)]).values
    return out.rename("SHADOW")


# ---------------------------------------------------------------- data set
def build_data(fr, data_dir, vintage="2026-11", start="1959-01", end=None, policy="GS1"):
    """Seven variables: oil price, IP, CPI, core CPI, commodity prices (100 x log), the policy rate, and the
    credit spread BAA - GS10 (levels). Interior gaps (October 2025) are filled by linear interpolation of the
    transformed series, i.e. geometric interpolation of the indices. Returns (data, list of filled cells)."""
    raw = fr.load_vintage(vintage)
    if policy == "SHADOW":
        rate = load_shadow_rate(data_dir, raw["FEDFUNDS"])
    elif policy == "GS2":
        rate = load_gs2(data_dir)
    else:
        rate = raw[policy]
    cols = {
        "OIL": 100 * np.log(raw["OILPRICEx"]),
        "IP": 100 * np.log(raw["INDPRO"]),
        "CPI": 100 * np.log(raw["CPIAUCSL"]),
        "CORE": 100 * np.log(load_core_cpi(data_dir)),
        "PCOM": 100 * np.log(raw["WPSID62"]),
        policy: rate,
        "SPREAD": raw["BAA"] - raw["GS10"],
    }
    df = pd.DataFrame(cols)
    df.index = pd.PeriodIndex(df.index, freq="M")
    last = df.dropna().index[-1] if end is None else pd.Period(end, "M")
    df = df.loc[start:last]
    filled = [(str(t), c) for c in df.columns for t in df.index[df[c].isna()]]
    df = df.interpolate(limit_area="inside")
    if df.isna().any().any():
        raise ValueError(f"missing values at the sample edges: {df.columns[df.isna().any()].tolist()}")
    return df, filled


def covid_dummies(index, months=COVID_MONTHS):
    """T x m matrix of impulse dummies, one column per month in `months` that lies in `index`."""
    months = [m for m in months if pd.Period(m, "M") in index]
    return pd.DataFrame({f"d{m}": (index == pd.Period(m, "M")).astype(float) for m in months}, index=index)


# ---------------------------------------------------------------- VAR with dummies
def _regressors(Y, D, p):
    X, Yt = vt.lag_matrix(Y, p, const=True)
    Dt = np.asarray(D, float)[p:] if D is not None and np.size(D) else np.zeros((len(Yt), 0))
    return X, Dt, Yt


def fit_varx(Y, p, D=None):
    """OLS VAR(p) with exogenous columns D (T x m, aligned with Y). Returns (B, Bd, residuals, Sigma) with
    B = [constant; lags] as in var_tools and Bd the dummy coefficients. Sigma uses the dof T - p - k - m."""
    Y = np.asarray(Y, float)
    X, Dt, Yt = _regressors(Y, D, p)
    Z = np.hstack([X, Dt])
    C, *_ = np.linalg.lstsq(Z, Yt, rcond=None)
    E = Yt - Z @ C
    Sigma = E.T @ E / (len(Yt) - Z.shape[1])
    return C[:X.shape[1]], C[X.shape[1]:], E, Sigma


def _simulate_x(Y, B, Bd, D, E, p, rng, keep):
    """Bootstrap sample of a VAR with dummies: residuals drawn from rows `keep` (dummy months excluded, their
    residuals are zero by construction)."""
    T = len(Y)
    Dm = np.asarray(D, float) if D is not None and np.size(D) else np.zeros((T, 0))
    Eb = E[rng.choice(keep, len(E))]
    Yb = Y.copy()
    for t in range(p, T):
        x = np.concatenate([np.ones(1)] + [Yb[t - j] for j in range(1, p + 1)])
        Yb[t] = x @ B + Dm[t] @ Bd + Eb[t - p]
    return Yb


def kilian_varx(Y, p, D, responses, reps1=500, reps2=500, seed=0):
    """Kilian (1998) bootstrap-after-bootstrap for the VAR with dummies (bias correction of the lag slopes only,
    as in var_tools.kilian_bootstrap_irf). Returns dict(point, draws, delta)."""
    rng = np.random.default_rng(seed)
    Y = np.asarray(Y, float)
    n = Y.shape[1]
    B, Bd, E, _ = fit_varx(Y, p, D)
    keep = np.flatnonzero(np.abs(E).sum(1) > 1e-10)
    slopes = np.array([fit_varx(_simulate_x(Y, B, Bd, D, E, p, rng, keep), p, D)[0][1:] for _ in range(reps1)])
    bias = slopes.mean(0) - B[1:]
    Bc, delta = vt.bias_correct(B, bias, n, p)
    X, Dt, Yt = _regressors(Y, D, p)
    Ec = Yt - X @ Bc - Dt @ Bd
    Sc = Ec[keep].T @ Ec[keep] / (len(keep) - X.shape[1])
    draws = []
    for _ in range(reps2):
        Bb, _, _, Sb = fit_varx(_simulate_x(Y, Bc, Bd, D, Ec, p, rng, keep), p, D)
        draws.append(responses(vt.bias_correct(Bb, bias, n, p)[0], Sb))
    return dict(point=responses(Bc, Sc), draws=np.array(draws), delta=delta)


# ---------------------------------------------------------------- BVAR with COVID volatility scaling
def lp_scales(index, s0, s1, s2, rho, start="2020-03"):
    """Lenza & Primiceri (2022): residual scale s_t = 1 before `start`; s0, s1, s2 in its first three months;
    afterwards 1 + (s2 - 1) rho^(t - t2), decaying back to 1."""
    s = np.ones(len(index))
    t0 = index.get_loc(pd.Period(start, "M")) if pd.Period(start, "M") in index else None
    if t0 is None:
        return s
    for j, v in enumerate([s0, s1, s2]):
        if t0 + j < len(s):
            s[t0 + j] = v
    for t in range(t0 + 3, len(s)):
        s[t] = 1 + (s2 - 1) * rho ** (t - t0 - 2)
    return s


def fit_bvar_lp(Y, p, lam, scales, tau="10lam"):
    """BVAR of bvar_tools with each observation t divided by its scale s_t (scales: length T, aligned with Y).
    The log marginal likelihood includes the Jacobian -n sum(log s_t). With all scales 1 it equals
    bvar_tools.fit_bvar."""
    Y = np.asarray(Y, float)
    n = Y.shape[1]
    tau_v = 10 * lam if tau == "10lam" else tau
    Yd, Xd = bt.dummies(Y, p, lam, tau_v)
    X, Yt = vt.lag_matrix(Y, p, const=True)
    s = np.asarray(scales, float)[p:, None]
    Xs, Ys = np.vstack([X / s, Xd]), np.vstack([Yt / s, Yd])
    XtX = Xs.T @ Xs
    B = np.linalg.solve(XtX, Xs.T @ Ys)
    S = (Ys - Xs @ B).T @ (Ys - Xs @ B)
    dof = Ys.shape[0] - Xs.shape[1]
    log_ml = bt._log_c(Ys, Xs) - bt._log_c(Yd, Xd) - n * np.log(s).sum()
    return dict(B=B, S=S, dof=dof, XtX_inv=np.linalg.inv(XtX), log_ml=log_ml, lam=lam, tau=tau_v, p=p,
                Sigma_mean=S / (dof - n - 1))


def optimise_lp(Y, index, p, start="2020-03"):
    """Choose lambda, s0, s1, s2 and rho by maximising the marginal likelihood (flat priors, s >= 1,
    0 < rho < 1). Returns (posterior dict, parameters dict, scales)."""
    from scipy.optimize import minimize

    def unpack(th):
        lam = np.exp(th[0])
        s0, s1, s2 = 1 + np.exp(th[1:4])
        rho = 1 / (1 + np.exp(-th[4]))
        return lam, s0, s1, s2, rho

    def neg(th):
        lam, s0, s1, s2, rho = unpack(th)
        with np.errstate(all="ignore"):
            v = fit_bvar_lp(Y, p, lam, lp_scales(index, s0, s1, s2, rho, start))["log_ml"]
        return -v if np.isfinite(v) else 1e12

    best = None
    for s_init in [2.0, 5.0, 15.0]:
        th0 = np.array([np.log(0.2), np.log(s_init), np.log(s_init), np.log(s_init / 2), 1.0])
        r = minimize(neg, th0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-4))
        if best is None or r.fun < best.fun:
            best = r
    lam, s0, s1, s2, rho = unpack(best.x)
    sc = lp_scales(index, s0, s1, s2, rho, start)
    params = dict(lam=lam, s0=s0, s1=s1, s2=s2, rho=rho, log_ml=-best.fun)
    return fit_bvar_lp(Y, p, lam, sc), params, sc


# ---------------------------------------------------------------- FAVAR with another policy rate
def favar_panel(fr, vintage, start, end, policy="GS1", max_missing=0.10):
    """Like favar_tools.bbe_panel, but the observed policy variable is `policy` (a level, removed from the panel)
    instead of the funds rate, which stays in the panel. Returns (Z, Y, sd, codes, dropped)."""
    raw = fr.load_vintage(vintage)
    codes = ft.bbe_codes(fr.tcodes())
    X = fr.remove_outliers(fr.transform(raw, codes))
    X.index = pd.PeriodIndex(X.index, freq="M")
    X = X.loc[start:end]
    Y = raw[policy].copy()
    Y.index = pd.PeriodIndex(Y.index, freq="M")
    Y = Y.loc[start:end].rename(policy)
    X = X.drop(columns=policy)
    share_missing = X.isna().mean()
    dropped = sorted(share_missing[share_missing > max_missing].index)
    X = X.drop(columns=dropped)
    sd = X.std()
    Z = ft.standardize(ft.em_fill(ft.standardize(X)))
    return Z, Y, sd, codes, dropped


# ---------------------------------------------------------------- proxy SVAR with dummies
def mbb_proxy_varx(Y, p, D, z, H, policy=-1, size=0.25, reps=1000, block=None, seed=0):
    """Jentsch & Lunsford (2019) moving-block bootstrap of the proxy SVAR, for the VAR with dummies (the
    dummies stay at their dates; residual-instrument blocks are resampled). Returns (draws, block length)."""
    Y = np.asarray(Y, float)
    T, n = Y.shape
    B, Bd, U, _ = fit_varx(Y, p, D)
    Te = len(U)
    ell = block or int(round(5.03 * Te ** 0.25))
    nblocks = int(np.ceil(Te / ell))
    cU = np.array([U[s:s + Te - ell + 1].mean(0) for s in range(ell)])
    Dm = np.asarray(D, float)
    rng = np.random.default_rng(seed)
    draws = np.empty((reps, H + 1, n))
    for r in range(reps):
        st = rng.choice(np.arange(Te - ell + 1), nblocks)
        idx = (st[:, None] + np.arange(ell)).ravel()[:Te]
        pos = np.tile(np.arange(ell), nblocks)[:Te]
        Ub, zb = U[idx] - cU[pos], z[idx]
        Yb = Y.copy()
        for t in range(p, T):
            x = np.concatenate([np.ones(1)] + [Yb[t - j] for j in range(1, p + 1)])
            Yb[t] = x @ B + Dm[t] @ Bd + Ub[t - p]
        Bb, _, Ubb, _ = fit_varx(Yb, p, D)
        draws[r] = vt.ma_coefficients(Bb, n, p, H) @ pt.impact_vector(Ubb, zb, policy, size)
    return draws, ell
