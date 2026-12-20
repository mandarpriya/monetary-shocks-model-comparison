"""FAVAR tools (Bernanke, Boivin & Eliasz 2005, two-step estimator) shared by the comparison notebooks.

  GROUPS / slow_series    FRED-MD groups and BBE's slow-moving classification
  bbe_panel               transformed, outlier-cleaned, EM-filled, standardised panel X and the funds rate Y
  pcs                     principal components normalised F'F/T = I
  bbe_factors             factor space from all series, funds rate purged using slow-moving factors
  loadings                regression of every series on [F, Y]
  responses_all           VAR-state responses mapped to every series, in natural units
"""
import numpy as np
import pandas as pd

GROUPS = {
    "output": ["RPI", "W875RX1", "INDPRO", "IPFPNSS", "IPFINAL", "IPCONGD", "IPDCONGD", "IPNCONGD", "IPBUSEQ",
               "IPMAT", "IPDMAT", "IPNMAT", "IPMANSICS", "IPB51222S", "IPFUELS", "CUMFNS"],
    "labor": ["HWI", "HWIURATIO", "CLF16OV", "CE16OV", "UNRATE", "UEMPMEAN", "UEMPLT5", "UEMP5TO14", "UEMP15OV",
              "UEMP15T26", "UEMP27OV", "CLAIMSx", "PAYEMS", "USGOOD", "CES1021000001", "USCONS", "MANEMP",
              "DMANEMP", "NDMANEMP", "SRVPRD", "USTPU", "USWTRADE", "USTRADE", "USFIRE", "USGOVT",
              "CES0600000007", "AWOTMAN", "AWHMAN", "CES0600000008", "CES2000000008", "CES3000000008"],
    "housing": ["HOUST", "HOUSTNE", "HOUSTMW", "HOUSTS", "HOUSTW", "PERMIT", "PERMITNE", "PERMITMW", "PERMITS",
                "PERMITW"],
    "consumption_orders": ["DPCERA3M086SBEA", "CMRMTSPLx", "RETAILx", "ACOGNO", "AMDMNOx", "ANDENOx", "AMDMUOx",
                           "BUSINVx", "ISRATIOx", "UMCSENTx"],
    "money": ["M1SL", "M2SL", "M2REAL", "BOGMBASE", "TOTRESNS", "NONBORRES", "BUSLOANS", "REALLN", "NONREVSL",
              "CONSPI", "MZMSL", "DTCOLNVHFNM", "DTCTHFNM", "INVEST"],
    "rates_fx": ["FEDFUNDS", "CP3Mx", "TB3MS", "TB6MS", "GS1", "GS5", "GS10", "AAA", "BAA", "COMPAPFFx",
                 "TB3SMFFM", "TB6SMFFM", "T1YFFM", "T5YFFM", "T10YFFM", "AAAFFM", "BAAFFM", "TWEXAFEGSMTHx",
                 "EXSZUSx", "EXJPUSx", "EXUSUKx", "EXCAUSx"],
    "prices": ["WPSFD49207", "WPSFD49502", "WPSID61", "WPSID62", "OILPRICEx", "PPICMM", "CPIAUCSL", "CPIAPPSL",
               "CPITRNSL", "CPIMEDSL", "CUSR0000SAC", "CUSR0000SAD", "CUSR0000SAS", "CPIULFSL", "CUSR0000SA0L2",
               "CUSR0000SA0L5", "PCEPI", "DDURRG3M086SBEA", "DNDGRG3M086SBEA", "DSERRG3M086SBEA"],
    "stocks": ["S&P 500", "S&P div yield", "S&P PE ratio", "VIXCLSx"],
}
GROUP_OF = {s: g for g, members in GROUPS.items() for s in members}
SLOW_GROUPS = {"output", "labor", "prices"}
SLOW_EXTRA = {"DPCERA3M086SBEA", "CMRMTSPLx", "RETAILx"}            # real consumption and sales
RATES_IN_LEVELS = ["CP3Mx", "TB3MS", "TB6MS", "GS1", "GS5", "GS10", "AAA", "BAA"]


def bbe_codes(tcodes):
    """BBE's transformations: FRED-MD tcodes, but first log differences instead of second (6 -> 5) and interest
    rates in levels."""
    codes = tcodes.copy()
    codes[codes == 6] = 5
    codes[[c for c in RATES_IN_LEVELS if c in codes.index]] = 1
    return codes


def standardize(df):
    return (df - df.mean()) / df.std()


def em_fill(Z, k=8, tol=1e-6, max_iter=500):
    """Fill missing cells of a standardised panel with a k-factor PCA fit, iterating until the fill settles
    (Stock & Watson 2002; McCracken & Ng 2016). Observed cells are never changed."""
    M = Z.isna().values
    A = np.where(M, 0.0, Z.values)
    for _ in range(max_iter):
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        A_new = np.where(M, (U[:, :k] * s[:k]) @ Vt[:k], Z.values)
        change = np.sum((A_new - A) ** 2) / np.sum(A ** 2)
        A = A_new
        if change < tol:
            break
    return pd.DataFrame(A, index=Z.index, columns=Z.columns)


def bbe_panel(fr, vintage, start, end, max_missing=0.10):
    """Panel for the FAVAR from a fredmd_realtime module `fr`: returns (Z standardised T x N, Y funds rate in
    levels, sd of each transformed series, codes used, list of dropped series)."""
    raw = fr.load_vintage(vintage)
    codes = bbe_codes(fr.tcodes())
    X = fr.remove_outliers(fr.transform(raw, codes)).loc[start:end]
    Y = raw["FEDFUNDS"].loc[start:end].rename("FFR")
    X = X.drop(columns="FEDFUNDS")
    share_missing = X.isna().mean()
    dropped = sorted(share_missing[share_missing > max_missing].index)
    X = X.drop(columns=dropped)
    sd = X.std()
    Z = standardize(em_fill(standardize(X)))
    return Z, Y, sd, codes, dropped


def slow_series(columns):
    return [c for c in columns if GROUP_OF.get(c) in SLOW_GROUPS or c in SLOW_EXTRA]


def pcs(A, k):
    U, s, Vt = np.linalg.svd(np.asarray(A), full_matrices=False)
    return np.sqrt(A.shape[0]) * U[:, :k]


def bbe_factors(Z, Y, K):
    """BBE identification: C = first K PCs of all series; Fs = first K PCs of the slow series; regress C on
    [1, Fs, Y] and remove the funds-rate part: F = C - b_Y Y. Returns F (T x K DataFrame)."""
    T = len(Z)
    C = pcs(Z.values, K)
    Fs = pcs(Z[slow_series(Z.columns)].values, K)
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(T), Fs, Y.values]), C, rcond=None)
    return pd.DataFrame(C - np.outer(Y.values, b[-1]), index=Z.index, columns=[f"F{i + 1}" for i in range(K)])


def loadings(Z, S):
    """Lambda ((K+1) x N): regression of every standardised series on [1, F, Y]; the constant is dropped."""
    return np.linalg.lstsq(np.column_stack([np.ones(len(S)), S.values]), Z.values, rcond=None)[0][1:]


def to_units(resp_std, sd, tcode):
    """Response of a standardised transformed series -> response of its level, in natural units."""
    r = resp_std * sd
    if tcode in (2, 5):
        r = np.cumsum(r)
    if tcode in (4, 5):
        r = 100 * r
    return r


def responses_all(state_resp, Lam, columns, sd, codes):
    """Map VAR-state responses ((H+1) x (K+1), funds rate last) to every series: DataFrame (H+1) x (1 + N)."""
    out = {"FEDFUNDS": state_resp[:, -1]}
    Rz = state_resp @ Lam
    for j, col in enumerate(columns):
        out[col] = to_units(Rz[:, j], sd[col], codes[col])
    return pd.DataFrame(out)
