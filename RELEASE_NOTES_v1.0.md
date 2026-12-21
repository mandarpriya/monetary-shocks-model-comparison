One US monetary policy shock, estimated with a sequence of models on the same FRED-MD data
(via fredmd-realtime, every vintage since 1999-08), framed after Miranda-Agrippino & Ricco (2021).

## Notebooks
- 04 VAR and Cholesky SVAR (Kilian bias-corrected bootstrap): the price puzzle
- 05 FAVAR (Bernanke, Boivin & Eliasz 2005): information from ~120 series
- 06 Bayesian VAR, Minnesota prior with lambda by marginal likelihood: shrinkage vs information
- 07 Proxy SVAR with high-frequency instruments (FF4, MPI): the information effect
- 08 Real-time forecast race over 245 vintages, with forecast combinations
- 09 Full sample 1959–2026: 1-year rate at the zero bound, oil, core CPI, credit spread,
  COVID volatility scaling (Lenza & Primiceri 2022), October 2025 data gap
- 10a Replication of Tenreyro & Thwaites (2016), state-dependent local projections
- 10b The same method on monthly data 1960–2026

## Main findings
- Small VARs show a price puzzle; more information (FAVAR, medium BVAR) or better identification
  (the MPI instrument) removes it, shrinkage alone does not.
- In real time the unrestricted VAR forecasts worst; only information-rich models beat an AR benchmark.
- With data to 2026 and timing identification the price puzzle returns; the FF4 instrument still
  gives falling prices.
- Whether policy is weaker in recessions depends on shock, sample and state definition; that hikes
  bite and cuts do little holds in both datasets.

Instrument files (Miranda-Agrippino & Ricco) and the external series for notebook 09 are not included;
see the README for sources. Tenreyro & Thwaites' data are included under CC-BY 4.0.
