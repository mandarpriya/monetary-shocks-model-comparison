# monetary-shocks-model-comparison

"One US monetary policy shock, estimated with a sequence of models on the same data, each fixing a specific
weakness of the one before: VAR → SVAR → FAVAR → BVAR, then identification by an external instrument and a
real-time forecast race. Framed after Miranda-Agrippino & Ricco (2021)".

Data: [fredmd-realtime](https://github.com/mandarpriya/fredmd-realtime), every FRED-MD vintage since 1999-08.
Common sample 1959–2007 (before the zero lower bound), latest vintage 2026-11.

| Notebook | Model | What it adds | Status |
|---|---|---|---|
| `04_var_svar.ipynb` | VAR, Cholesky SVAR | dynamics; a causal shock from timing assumptions; shows the price puzzle | done |
| `05_favar.ipynb` | FAVAR (Bernanke, Boivin & Eliasz 2005) | information from ~120 series through factors | planned |
| `06_bvar.ipynb` | Bayesian VAR, Minnesota prior | shrinkage: many variables and long lags without overfitting | planned |
| `07_proxy_svar.ipynb` | Proxy SVAR / SVAR-IV | identification by an external high-frequency instrument | planned |
| `08_forecast_race.ipynb` | all | real-time out-of-sample forecasts using the vintages | planned |

`var_tools.py` holds the VAR code shared by all notebooks (OLS VAR, lag selection, stability, Cholesky responses,
residual bootstrap), written out in numpy so each step can be read; notebook 04 checks it against statsmodels.

## First result (notebook 04)

After a 25 bp tightening, a 3- or 4-variable Cholesky SVAR on 1959–2007 gives an industrial-production trough of
about −0.27 % after 16 months, but consumer prices **rise** for years (+0.09 % at 12 months, bootstrap band above
zero): the price puzzle. Adding commodity prices helps little on this sample; on BBE's 1959–2001 sample the CPI
response at 48 months goes from +0.05 % (3 variables) to −0.06 % (with commodity prices) to −0.26 % in the FAVAR.

## Setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # includes fredmd-realtime from GitHub
```

## References

* Miranda-Agrippino, S. & Ricco, G. (2021). The transmission of monetary policy shocks. *American Economic Journal:
  Macroeconomics* 13(3), 74–107.
* Christiano, L., Eichenbaum, M. & Evans, C. (1999). Monetary policy shocks: what have we learned and to what end?
  *Handbook of Macroeconomics* 1A, 65–148.
* Sims, C. A. (1992). Interpreting the macroeconomic time series facts: the effects of monetary policy. *European
  Economic Review* 36(5), 975–1000.
* Bernanke, B. S., Boivin, J. & Eliasz, P. (2005). Measuring the effects of monetary policy: a factor-augmented
  vector autoregressive (FAVAR) approach. *Quarterly Journal of Economics* 120(1), 387–422.
* McCracken, M. W. & Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. *Journal of Business &
  Economic Statistics* 34(4), 574–589.
