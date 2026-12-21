# monetary-shocks-model-comparison
"One US monetary policy shock, estimated with a sequence of models on the same data, each fixing a specific
weakness of the one before: VAR → SVAR → FAVAR → BVAR, then identification by an external instrument and a
real-time forecast race. Framed after Miranda-Agrippino & Ricco (2021)."

Data: [fredmd-realtime](https://github.com/mandarpriya/fredmd-realtime), every FRED-MD vintage since 1999-08.
Common sample 1959–2007 (before the zero lower bound), latest vintage 2026-11.

| Notebook | Model | What it adds | Status |
|---|---|---|---|
| `04_var_svar.ipynb` | VAR, Cholesky SVAR | dynamics; a causal shock from timing assumptions; shows the price puzzle | done |
| `05_favar.ipynb` | FAVAR (Bernanke, Boivin & Eliasz 2005) | information from ~120 series through factors | done |
| `06_bvar.ipynb` | Bayesian VAR, Minnesota prior | shrinkage: many variables and long lags without overfitting | done |
| `07_proxy_svar.ipynb` | Proxy SVAR / SVAR-IV | identification by an external high-frequency instrument | done |
| `08_forecast_race.ipynb` | all | real-time out-of-sample forecasts using the vintages | done |
| `09_full_sample.ipynb` | VAR, BVAR, FAVAR, proxy SVAR | 1959–2026: 1-year rate as policy variable, credit spread, oil price, core CPI; COVID down-weighted (Lenza & Primiceri 2022) | done |
| `10a_tenreyro_thwaites.ipynb` | smooth-transition local projections (Tenreyro & Thwaites 2016) | replication: is policy weaker in recessions? | done |
| `10b_state_dependence.ipynb` | the same, on monthly FRED-MD 1960–2026 | state dependence and hikes vs cuts with our identified shock | done |

`var_tools.py` holds the VAR code shared by all notebooks (OLS VAR, lag selection, stability, Cholesky responses,
residual bootstrap, Kilian's (1998) bias-corrected bootstrap), written out in numpy so each step can be read;
notebook 04 checks it against statsmodels. `bvar_tools.py` holds the Bayesian VAR (Minnesota and sum-of-coefficients priors as dummy observations, closed-form
posterior, marginal likelihood for the tightness). `favar_tools.py` holds the FAVAR steps (panel, BBE identification,
loadings) and reproduces the [FAVAR-BBE-FRED-MD](https://github.com/mandarpriya/FAVAR-BBE-FRED-MD) replication exactly.
`forecast_tools.py` runs the real-time forecast race (each origin estimated only on its own vintage).
`full_sample_tools.py` builds the 1959–2026 data and holds the VAR with COVID dummies and the BVAR with the
Lenza–Primiceri (2022) COVID volatility scaling.
`stlp_tools.py` is a Python port of Tenreyro & Thwaites' smooth-transition local projections (with Driscoll–Kraay
standard errors and their block bootstrap); their data are in `data/tenreyro_thwaites/` (CC-BY 4.0).
`proxy_tools.py` holds the proxy SVAR (impact vector from the instrument, first-stage F, moving-block bootstrap of
Jentsch & Lunsford 2019).

**Instrument data, not included.** Notebook 07 reads `Instruments_web.xlsx` (Miranda-Agrippino & Ricco 2021) and
`MirandaAgrippino2017_UnsurprisingShocks_OrthogonalSurprises.xlsx` (for the Gertler–Karadi FF4 series) from
`~/Downloads`; both are on the Code & Data page of silviamirandaagrippino.com. Change `DATA` in the notebook if
they are elsewhere.

## Results so far

25 bp funds-rate shock, 1959–2007, vintage 2026-11, Cholesky identification, 13 lags. Response at 12 / 48 months:

| | VAR3 | VAR4 (+ commodity prices) | BVAR4 (same 4, shrunk) | FAVAR (K = 3) | BVAR19 |
|---|---|---|---|---|---|
| Industrial production (%) | −0.24 / −0.26 | −0.25 / −0.26 | −0.19 / −0.29 | −0.48 / −0.16 | −0.13 / +0.02 |
| CPI (%) | +0.09 / +0.07 | +0.08 / +0.03 | +0.09 / +0.11 | +0.02 / −0.20 | +0.04 / −0.06 |
| Funds rate (pp) | 0.11 / 0.03 | 0.10 / 0.02 | 0.13 / 0.03 | 0.00 / −0.04 | 0.06 / −0.01 |

* **Price puzzle.** In the small VARs the price level rises for years after a tightening (90 % band above zero at
  12 months). Both information-rich models, the FAVAR and the 19-variable BVAR, remove most of it.
* **Shrinkage alone** (BVAR4 vs VAR4, λ = 0.18 by marginal likelihood) narrows the 90 % bands by about a fifth to a
  quarter in the first two years but leaves the price puzzle: it cures estimation noise, not missing information.
* **Output.** The FAVAR gives the largest, hump-shaped fall; the BVAR19's is smaller and shorter.
* **Kilian's bias correction** makes the small VARs' responses more persistent (it lengthens the price puzzle) and
  changes the FAVAR little.

**Identification by instrument** (notebook 07): the same VAR4, the shock identified with monthly high-frequency
surprises (1991–2007 overlap) instead of the Cholesky timing restriction.

| VAR4, response at 12 / 48 months | Cholesky | Proxy: FF4, raw surprise | Proxy: MPI, information-robust |
|---|---|---|---|
| Industrial production (%) | −0.25 / −0.26 | +0.03 / −0.09 | −0.25 / −0.13 |
| CPI (%) | +0.08 / +0.03 | +0.05 / +0.11 | −0.08 / −0.14 |
| First-stage robust F | | 24.3 | 13.8 |

* **Raw FF4 surprises** carry the Fed's information: output rises on impact and prices drift up after a "tightening".
* **MPI** (FF4 purged of the Greenbook information) gives falling output and **no price puzzle in the small VAR**:
  better identification does what more information did in the FAVAR and BVAR19.
* The bands are wide (instrument only 1991–2007, MPI below the strict weak-instrument threshold of about 23).

**Forecasting in real time** (notebook 08): 245 forecast origins 1999-08 to 2019-12, each model estimated only on
the FRED-MD vintage of its month and scored against vintage 2026-11. RMSE relative to an AR benchmark (below 1 =
better), all origins except 2008-12:

| | VAR4 | BVAR4 | BVAR17 | FAVAR |
|---|---|---|---|---|
| IP growth, 1 / 3 months | 1.08 / 1.18 | 1.02 / 1.10 | **0.91 / 0.85** | 1.03 / 1.11 |
| CPI inflation, 1 / 12 months | 1.00 / 1.25 | 0.97 / 1.08 | 1.00 / 1.13 | 0.99 / 1.33 |
| Funds rate (to 2007), 6 / 12 months | 1.39 / 1.42 | 1.19 / 1.20 | 1.03 / 0.88 | **0.82 / 0.74** |

* The unrestricted VAR4 overfits and is the worst forecaster; shrinkage (BVAR4) improves it everywhere.
* Only the information-rich models beat the AR: the medium BVAR for output, the FAVAR for the funds rate. Inflation
  is hard to beat with any model.
* In December 2008 the medium BVAR turned explosive (largest root 1.21), driven by the monetary base, which grew by
  20–26 log points a month; without the base it is stable.
* Averaging the four models (equal weights or weights by past accuracy) avoids the worst outcomes and is at or just
  below the AR at short horizons, but does not beat the best single model in each row: insurance, not a winner.

**The full sample, 1959–2026** (notebook 09): 1-year rate (GS1) as policy variable, VAR7 with oil, core CPI and a
credit spread, COVID handled by dummies (OLS) and volatility scaling (BVAR), October 2025 CPI interpolated.
25 bp shock to the 1-year rate, response at 12 / 48 months:

| | IP (%) | CPI (%) | Core CPI (%) |
|---|---|---|---|
| VAR7, Cholesky | −0.08 / −0.14 | +0.09 / +0.11 | +0.09 / +0.15 |
| FAVAR (1-year rate), Cholesky | −0.20 / −0.11 | +0.13 / +0.11 | |
| Proxy SVAR, FF4 instrument | −0.20 / +0.13 | −0.19 / −0.58 | −0.16 / −0.52 |
| VAR7 cut at 2007, funds rate | −0.29 / −0.24 | +0.06 / −0.01 | +0.06 / +0.03 |

* With timing (Cholesky) identification the price puzzle returns in the full sample, even in the FAVAR, and the
  output effect is much weaker than before 2008. Starting in 1979 removes most of the puzzle.
* The FF4 instrument (robust F 19) still gives falling prices; MPI is weak for the 1-year rate (robust F 6.2).
* COVID shocks were 4.5, 8.6 and 3.1 times normal size in March–May 2020 (half-life about six months); the scaling
  raises the marginal likelihood by about 250 log points but barely changes the responses.

**State dependence** (notebooks 10a–10b):

* *Replication* (1969–2002, Romer & Romer shocks): their shocks are reproduced exactly; after a 1 pp tightening GDP
  falls by up to 0.84 % in expansions but 0.31 % in recessions, the price level falls clearly only in expansions.
  The GDP difference is not significant with corrected inference (t ≈ −1.1); the price difference is (t ≈ −2.4 at
  12 quarters). Two indexing details in their MATLAB code are documented; fixing the scaling one strengthens their
  result.
* *Monthly 1960–2026* (VAR7 shock, 25 bp): no support for weaker effects in recessions; the point estimates point
  the other way, but nothing is significant.
* *Hikes vs cuts:* in both datasets tightenings lower output and cuts do little, the more robust asymmetry.

**External data for notebook 09** (in `~/Downloads`, not in the repo): `CPI_Data.xlsx` (BLS series CUSR0000SA0L1E,
core CPI), `GS2.csv` (FRED), `WuXiaShadowRate.xlsx` (Atlanta Fed).

## Setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # includes fredmd-realtime from GitHub
```

## References

* Croushore, D. & Stark, T. (2001). A real-time data set for macroeconomists. *Journal of Econometrics* 105(1),
  111–130.
* Gertler, M. & Karadi, P. (2015). Monetary policy surprises, credit costs, and economic activity. *American
  Economic Journal: Macroeconomics* 7(1), 44–76.
* Miranda-Agrippino, S. & Ricco, G. (2021). The transmission of monetary policy shocks. *American Economic Journal:
  Macroeconomics* 13(3), 74–107.
* Christiano, L., Eichenbaum, M. & Evans, C. (1999). Monetary policy shocks: what have we learned and to what end?
  *Handbook of Macroeconomics* 1A, 65–148.
* Sims, C. A. (1992). Interpreting the macroeconomic time series facts: the effects of monetary policy. *European
  Economic Review* 36(5), 975–1000.
* Bernanke, B. S., Boivin, J. & Eliasz, P. (2005). Measuring the effects of monetary policy: a factor-augmented
  vector autoregressive (FAVAR) approach. *Quarterly Journal of Economics* 120(1), 387–422.
* Lenza, M. & Primiceri, G. E. (2022). How to estimate a vector autoregression after March 2020. *Journal of
  Applied Econometrics* 37(4), 688–699.
* Tenreyro, S. & Thwaites, G. (2016). Pushing on a string: US monetary policy is less powerful in recessions.
  *American Economic Journal: Macroeconomics* 8(4), 43–74.
* McCracken, M. W. & Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. *Journal of Business &
  Economic Statistics* 34(4), 574–589.
