"""Real-time forecast race (notebook 08).

At every forecast origin (an FRED-MD vintage) each model is estimated only on the data in that vintage, from
1959-01 to the last month in which industrial production, the CPI, commodity prices and the funds rate are all
observed (T), and forecasts T+1 ... T+H by iterating its own equations. Forecasts are then compared with the
outcomes in the latest vintage.

  CORE, MEDIUM          the VAR4 variables and the 17-variable set of the medium BVAR
  realtime_raw          one vintage, with its gaps filled only from older vintages (no look-ahead)
  model_data            100 x log levels (rates and ratios in levels)
  iterate               iterated forecasts from a VAR's coefficient matrix
  ar_growth / ar_level  AR benchmarks with the lag order chosen by BIC
  favar_forecast        the FAVAR of notebook 05 used as a forecasting model
  forecast_origin       all five models at one origin
  score / dm_test       relative RMSE and Diebold-Mariano tests
"""
import math

import numpy as np
import pandas as pd

import var_tools as vt
import bvar_tools as bt
import favar_tools as ft

CORE = ["INDPRO", "CPIAUCSL", "WPSID62", "FEDFUNDS"]
# the 19 series of BVAR19 (notebook 06) minus PCEPI and DPCERA3M086SBEA, which are missing from the early vintages
MEDIUM = ["PAYEMS", "CPIAUCSL", "WPSID62", "INDPRO", "CUMFNS", "UNRATE", "HOUST", "CES0600000008", "WPSFD49207",
          "RPI", "FEDFUNDS", "M1SL", "M2SL", "BOGMBASE", "S&P 500", "GS10", "BAA"]
LEVELS = {"CUMFNS", "UNRATE", "FEDFUNDS", "GS10", "BAA"}
START = "1959-01"


def realtime_raw(fr, vintage, previous=None):
    """The vintage's raw data and its forecast origin T (last month with all CORE series observed).
    Cells of the MEDIUM series that are missing up to T are filled from `previous` (an older vintage's filled
    data) where it has them, and a series that still ends before T is carried forward: both use only data that
    were available at the vintage's date."""
    raw = fr.load_vintage(vintage).loc[START:]
    T = raw[CORE].dropna().index[-1]
    med = raw[MEDIUM].loc[:T].copy()
    if previous is not None:
        med = med.fillna(previous.reindex(med.index)[MEDIUM])
    med = med.ffill()
    return raw, med, T


def model_data(med, cols):
    return pd.DataFrame({c: med[c] if c in LEVELS else 100 * np.log(med[c]) for c in cols})


def iterate(B, Y, p, H):
    """Forecasts (H x n) from a VAR with coefficients B ((1 + n p) x n, constant first), starting after Y's
    last row."""
    hist = [np.asarray(y, float) for y in np.asarray(Y)[-p:]]
    out = []
    for _ in range(H):
        x = np.concatenate([np.ones(1)] + [hist[-j] for j in range(1, p + 1)])
        y = x @ B
        out.append(y)
        hist.append(y)
    return np.array(out)


def _ar_bic(y, pmax):
    """AR(p) by OLS with p chosen by BIC on a common sample; returns (B, p)."""
    y = np.asarray(y, float)[:, None]
    best = None
    for p in range(1, pmax + 1):
        X, Yt = vt.lag_matrix(y[pmax - p:], p)
        B, *_ = np.linalg.lstsq(X, Yt, rcond=None)
        e = Yt - X @ B
        bic = len(e) * np.log(e.T @ e / len(e)).item() + (p + 1) * np.log(len(e))
        if best is None or bic < best[0]:
            best = (bic, p)
    p = best[1]
    B, *_ = np.linalg.lstsq(*vt.lag_matrix(y, p), rcond=None)
    return B, p


def ar_growth(logx, H, pmax=12):
    """AR on monthly growth (first difference of 100 x log); returns the forecast change of 100 x log over
    1..H months."""
    g = np.diff(np.asarray(logx, float))
    B, p = _ar_bic(g, pmax)
    return np.cumsum(iterate(B, g[:, None], p, H)[:, 0])


def ar_level(x, H, pmax=13):
    B, p = _ar_bic(x, pmax)
    return iterate(B, np.asarray(x, float)[:, None], p, H)[:, 0]


def favar_forecast(fr, vintage, T, H, K=3, p=13):
    """FAVAR of notebook 05 as a forecasting model: factors from the vintage's panel up to T, VAR(p) on
    [F, funds rate], factor forecasts mapped to IP and CPI growth through the regression of each series on
    [1, F, funds rate]. Returns forecast changes of 100 x log IP and CPI over 1..H months and the funds rate."""
    end = str(T)
    Z, Y, sd, codes, _ = ft.bbe_panel(fr, vintage, START, end)
    X = fr.remove_outliers(fr.transform(fr.load_vintage(vintage), codes)).loc[START:end]
    F = ft.bbe_factors(Z, Y, K)
    S = pd.concat([F, Y], axis=1).values
    B, _, _ = vt.fit_var(S, p)
    path = iterate(B, S, p, H)
    coef = np.linalg.lstsq(np.column_stack([np.ones(len(S)), S]), Z[["INDPRO", "CPIAUCSL"]].values, rcond=None)[0]
    zhat = np.column_stack([np.ones(H), path]) @ coef
    out = {}
    for j, c in enumerate(["INDPRO", "CPIAUCSL"]):            # BBE codes: both are first log differences
        dlog = X[c].mean() + sd[c] * zhat[:, j]
        out[c] = 100 * np.cumsum(dlog)
    out["FEDFUNDS"] = path[:, -1]
    return out


def forecast_origin(fr, vintage, previous, H=12, p=13):
    """All five models at one origin. Returns (rows, filled MEDIUM data for the next origin, T, diagnostics:
    the BVARs' lambda and each VAR's largest companion root, > 1 meaning explosive forecasts).
    Each row: model, variable, horizon, forecast, where IP and CPI forecasts are changes of 100 x log from T
    and the funds rate is a level."""
    raw, med, T = realtime_raw(fr, vintage, previous)
    rows = []

    def add(model, var, path):
        for h in range(1, H + 1):
            rows.append((model, var, h, float(path[h - 1])))

    core = model_data(med, CORE)
    last = core.iloc[-1]
    add("AR", "INDPRO", ar_growth(core["INDPRO"], H))
    add("AR", "CPIAUCSL", ar_growth(core["CPIAUCSL"], H))
    add("AR", "FEDFUNDS", ar_level(core["FEDFUNDS"], H))

    B, _, _ = vt.fit_var(core.values, p)
    f = iterate(B, core.values, p, H)
    lam = {"root_VAR4": vt.companion(B, len(CORE), p)[1]}
    lam4, _ = bt.choose_lambda(core.values, p)
    B4 = bt.fit_bvar(core.values, p, lam4)["B"]
    f4 = iterate(B4, core.values, p, H)
    lam["BVAR4"] = lam4
    lam["root_BVAR4"] = vt.companion(B4, len(CORE), p)[1]
    for name, ff in [("VAR4", f), ("BVAR4", f4)]:
        for j, c in enumerate(CORE):
            if c == "WPSID62":
                continue
            add(name, c, ff[:, j] - (last[c] if c != "FEDFUNDS" else 0))

    medium = model_data(med, MEDIUM)
    lam17, _ = bt.choose_lambda(medium.values, p)
    lam["BVAR17"] = lam17
    B17 = bt.fit_bvar(medium.values, p, lam17)["B"]
    lam["root_BVAR17"] = vt.companion(B17, len(MEDIUM), p)[1]
    fm = iterate(B17, medium.values, p, H)
    for c in ["INDPRO", "CPIAUCSL", "FEDFUNDS"]:
        j = MEDIUM.index(c)
        add("BVAR17", c, fm[:, j] - (medium[c].iloc[-1] if c != "FEDFUNDS" else 0))

    fv = favar_forecast(fr, vintage, T, H)
    for c in ["INDPRO", "CPIAUCSL", "FEDFUNDS"]:
        add("FAVAR", c, fv[c])
    return rows, med, T, lam


def actuals(fr, vintage):
    """Outcomes from one vintage: 100 x log IP and CPI, funds rate in levels."""
    raw = fr.load_vintage(vintage).loc[START:]
    return pd.DataFrame({"INDPRO": 100 * np.log(raw["INDPRO"]), "CPIAUCSL": 100 * np.log(raw["CPIAUCSL"]),
                         "FEDFUNDS": raw["FEDFUNDS"]})


def attach_actuals(fc, act):
    """Add the realised outcome to each forecast row: for IP and CPI the change of 100 x log from T to T+h, for
    the funds rate its level at T+h. Growth is reported annualised (x 12 / h) for both forecast and outcome."""
    fc = fc.copy()
    fc["target"] = [T + h for T, h in zip(fc["T"], fc["h"])]
    a_end = act.reindex(fc["target"]).reset_index(drop=True)
    a_base = act.reindex(fc["T"]).reset_index(drop=True)
    vals = []
    for i, (v, h) in enumerate(zip(fc["variable"], fc["h"])):
        if v == "FEDFUNDS":
            vals.append(a_end.at[i, v])
        else:
            vals.append(a_end.at[i, v] - a_base.at[i, v])
    fc["actual"] = vals
    growth = fc["variable"] != "FEDFUNDS"
    for col in ["forecast", "actual"]:
        fc.loc[growth, col] = fc.loc[growth, col] * 12 / fc.loc[growth, "h"]
    fc["error"] = fc["actual"] - fc["forecast"]
    return fc


def dm_test(e_model, e_bench, h):
    """Diebold-Mariano test of equal squared error, Newey-West variance with h - 1 lags; two-sided p-value
    (normal). For nested models the test is conservative (Clark & West 2007)."""
    d = np.asarray(e_model) ** 2 - np.asarray(e_bench) ** 2
    n = len(d)
    dc = d - d.mean()
    var = dc @ dc / n
    for k in range(1, h):
        var += 2 * (1 - k / h) * (dc[k:] @ dc[:-k]) / n
    t = d.mean() / math.sqrt(var / n)
    return t, math.erfc(abs(t) / math.sqrt(2))


def score(fc, bench="AR"):
    """Relative RMSE (model / benchmark) and DM p-value for every variable, horizon and model."""
    out = []
    for (var, h), g in fc.groupby(["variable", "h"]):
        b = g[g.model == bench].set_index("origin")["error"]
        rb = np.sqrt((b ** 2).mean())
        for m, gm in g.groupby("model"):
            e = gm.set_index("origin")["error"].reindex(b.index)
            rel = np.sqrt((e ** 2).mean()) / rb
            p = np.nan if m == bench else dm_test(e.values, b.values, h)[1]
            out.append((var, h, m, rel, p, len(e), rb))
    return pd.DataFrame(out, columns=["variable", "h", "model", "rel_rmse", "dm_p", "n", "bench_rmse"])


def combine(fc, models, min_history=24):
    """Forecast combinations of `models`, added as two new models:
      "Mean"      equal-weight average of the models' forecasts;
      "Inv-MSE"   weights proportional to 1 / MSE (Bates & Granger 1969), each MSE computed only from the
                  forecasts whose target month lies at or before the origin's T (errors known at the time); equal
                  weights until every model has `min_history` such errors.
    Errors are measured with the outcomes of the scoring vintage, a small simplification of strict real time."""
    base = fc[fc.model.isin(models)]
    out = []
    for (var, h), g in base.groupby(["variable", "h"]):
        F = g.pivot_table(index="origin", columns="model", values="forecast")[models]
        E = g.pivot_table(index="origin", columns="model", values="error")[models]
        info = g.drop_duplicates("origin").set_index("origin")[["T", "target", "actual"]].loc[F.index]
        for o in F.index:
            known = info["target"] <= info.at[o, "T"]
            past = E[known.values].dropna()
            if len(past) >= min_history:
                w = 1 / (past ** 2).mean()
                w = w / w.sum()
            else:
                w = pd.Series(1 / len(models), index=models)
            for name, fval in [("Mean", F.loc[o].mean()), ("Inv-MSE", (F.loc[o] * w).sum())]:
                out.append((o, info.at[o, "T"], name, var, h, fval, info.at[o, "target"], info.at[o, "actual"]))
    comb = pd.DataFrame(out, columns=["origin", "T", "model", "variable", "h", "forecast", "target", "actual"])
    comb["error"] = comb["actual"] - comb["forecast"]
    return pd.concat([fc, comb], ignore_index=True)
