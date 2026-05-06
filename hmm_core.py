"""
hmm_core.py
===========
Python port of the HMM-based stock market prediction system
from Catello et al. (arXiv:2310.03775).

Original MATLAB repo: https://github.com/valentinomario/HMM-Stock-Market-Prediction
"""

from __future__ import annotations
import os, pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 3-D ↔ 1-D INDEX MAPPING  (mirrors libs/map/)
# ─────────────────────────────────────────────

def to1d(x: int, y: int, z: int, mx: int, my: int) -> int:
    """1-based 3-D → 1-D mapping.  x varies fastest (innermost in MATLAB loop)."""
    return int((z - 1) * mx * my + (y - 1) * mx + x)


def to3d(n: int, mx: int, my: int):
    """1-based 1-D → 3-D mapping."""
    z = (n - 1) // (mx * my) + 1
    rem = (n - 1) % (mx * my)
    y = rem // mx + 1
    x = rem % mx + 1
    return int(x), int(y), int(z)


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

def download_data(ticker: str, csv_path: str | None = None) -> pd.DataFrame:
    """
    Load OHLC data for *ticker*.

    Priority:
      1. *csv_path* if provided  — must have columns Date,Open,High,Low,Close
      2. A local file named  ``<ticker>.csv``  in the working directory
      3. yfinance download (requires internet)

    CSV format expected:
        Date,Open,High,Low,Close
        2017-01-03,115.8,116.33,114.76,116.15
        ...
    """
    # ── try local CSV first ─────────────────────────────────────────
    paths_to_try = [p for p in [csv_path, f"{ticker}.csv", f"{ticker.upper()}.csv"] if p]
    for path in paths_to_try:
        if os.path.isfile(path):
            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            df = df[["Open", "High", "Low", "Close"]].dropna()
            print(f"  Loaded from CSV: {path}")
            return df

    # ── fall back to yfinance — fetch max history ───────────────────
    try:
        import yfinance as yf
        # "max" period fetches the full available history for the ticker
        df = yf.download(ticker, period="max", progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        if len(df) == 0:
            raise ValueError("yfinance returned empty DataFrame")
        return df
    except Exception as e:
        raise RuntimeError(
            f"Could not load data for '{ticker}'. "
            f"Provide a CSV file named '{ticker}.csv' with columns "
            f"Date,Open,High,Low,Close, or ensure internet access. "
            f"(yfinance error: {e})"
        ) from e


# ─────────────────────────────────────────────
# FEATURES
# ─────────────────────────────────────────────

def compute_features(df: pd.DataFrame):
    """Return (fracChange, fracHigh, fracLow) as numpy arrays."""
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    fc = (c - o) / o
    fh = (h - o) / o
    fl = (o - l) / o
    return fc, fh, fl


# ─────────────────────────────────────────────
# DISCRETIZATION
# ─────────────────────────────────────────────

def default_edges(dp):
    """Static bin edges from the paper."""
    ec = np.linspace(-0.1, 0.1, dp[0] + 1)
    eh = np.linspace(0.0,  0.1, dp[1] + 1)
    el = np.linspace(0.0,  0.1, dp[2] + 1)
    return ec, eh, el


def dynamic_edges(seq: np.ndarray, n_pts: int) -> np.ndarray:
    return np.linspace(seq.min(), seq.max(), n_pts + 1)


def matlab_discretize(seq: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    Replicate MATLAB's `discretize(A, edges)`:
    returns 1-based bin index, clipped to [1, n_bins].
    Bin k covers  edges[k-1] <= x < edges[k]  (last bin includes right endpoint).
    """
    n_bins = len(edges) - 1
    # searchsorted on interior edges: values on left boundary go to correct bin
    idx = np.searchsorted(edges[1:], seq, side="left") + 1   # 1-based
    return np.clip(idx, 1, n_bins).astype(np.int32)


def obs_to_1d(fc_d, fh_d, fl_d, dp) -> np.ndarray:
    """Map three discretized feature arrays to a 1-D observation array (1-based)."""
    return np.array([to1d(fc_d[i], fh_d[i], fl_d[i], dp[0], dp[1])
                     for i in range(len(fc_d))], dtype=np.int32)


# ─────────────────────────────────────────────
# GMM-BASED EMISSION INITIALISATION
# ─────────────────────────────────────────────

def _gmm_pdf_diag(pts: np.ndarray, weights, means, covars) -> np.ndarray:
    """
    Evaluate a GMM with diagonal covariance at a batch of 3-D points.
    pts    : (N, 3)
    weights: (K,)
    means  : (K, 3)
    covars : (K, 3)  — diagonal variances
    Returns: (N,)
    """
    N = pts.shape[0]
    result = np.zeros(N)
    d = 3
    for k in range(len(weights)):
        diff = pts - means[k]                          # (N, 3)
        exp_ = -0.5 * np.sum(diff ** 2 / covars[k], axis=1)
        log_norm = -0.5 * (d * np.log(2 * np.pi) + np.sum(np.log(covars[k])))
        result += weights[k] * np.exp(exp_ + log_norm)
    return result


def init_emissions(cont_obs: np.ndarray, dp, ec, eh, el,
                   n_states: int, n_mix: int) -> np.ndarray:
    """
    Mirrors the Gaussian-mixture emission initialisation in main.m:
      1. Fit a GMM with (n_states * n_mix) components on the continuous
         (fracChange, fracHigh, fracLow) training observations.
      2. Sort components by their fracChange mean.
      3. Assign n_mix consecutive components to each hidden state.
      4. Evaluate each state's mini-GMM at every discretised grid point
         to populate the emission probability table.
    """
    from sklearn.mixture import GaussianMixture

    total   = dp[0] * dp[1] * dp[2]
    n_gauss = n_states * n_mix

    print(f"    Fitting GMM with {n_gauss} components on {len(cont_obs)} observations …")
    gm = GaussianMixture(
        n_components=n_gauss,
        covariance_type="diag",
        reg_covar=1e-10,
        n_init=10,
        random_state=67,
    )
    gm.fit(cont_obs)

    # Sort all components by first feature mean (fracChange)
    order  = np.argsort(gm.means_[:, 0])
    means  = gm.means_[order]           # (n_gauss, 3)
    covars = gm.covariances_[order]     # (n_gauss, 3)

    # Build evaluation grid  — shape (total, 3)
    # Loop order matches MATLAB: x outer → y middle → z inner
    pts_list, idx_list = [], []
    for xi, x in enumerate(ec[:-1], 1):
        for yi, y in enumerate(eh[:-1], 1):
            for zi, z in enumerate(el[:-1], 1):
                pts_list.append([x, y, z])
                idx_list.append(to1d(xi, yi, zi, dp[0], dp[1]) - 1)   # 0-based

    pts     = np.array(pts_list)    # (total, 3)
    idx_arr = np.array(idx_list)    # (total,)

    emission_probs = np.zeros((n_states, total))

    for s in range(n_states):
        m  = means[s * n_mix : (s + 1) * n_mix]    # (n_mix, 3)
        cv = covars[s * n_mix : (s + 1) * n_mix]   # (n_mix, 3)
        w  = np.ones(n_mix) / n_mix

        probs = _gmm_pdf_diag(pts, w, m, cv)        # (total,)
        emission_probs[s, idx_arr] = probs

        row_sum = emission_probs[s].sum()
        emission_probs[s] /= row_sum if row_sum > 0 else 1.0

    # Numerical stability: no zero probabilities
    eps = 1e-12
    emission_probs = np.clip(emission_probs, eps, None)
    emission_probs /= emission_probs.sum(axis=1, keepdims=True)

    return emission_probs


# ─────────────────────────────────────────────
# TRAINING SEQUENCE CONSTRUCTION
# ─────────────────────────────────────────────

def build_sequences(obs_1d: np.ndarray, latency: int,
                    shift_by_one: bool) -> np.ndarray:
    """
    Build the matrix of training sequences.
    shift_by_one=True  → sliding window (window shifts by 1 day)
    shift_by_one=False → non-overlapping windows (window shifts by latency days)
    """
    n = len(obs_1d)
    if shift_by_one:
        total = n - latency + 1
        seqs  = np.array([obs_1d[i : i + latency] for i in range(total)])
    else:
        total = n // latency
        seqs  = np.array([obs_1d[i * latency : (i + 1) * latency]
                          for i in range(total)])
    return seqs   # (total, latency) — values are 1-based


# ─────────────────────────────────────────────
# HMM TRAINING  (Baum-Welch via hmmlearn)
# ─────────────────────────────────────────────

def train_hmm(seqs: np.ndarray, n_states: int,
              emission_probs: np.ndarray, max_iter: int,
              verbose: bool = False):
    """
    Train a discrete (categorical) HMM using the Baum-Welch algorithm.
    Emissions are initialised from the GMM-based matrix.
    """
    try:
        from hmmlearn.hmm import CategoricalHMM
    except ImportError:
        from hmmlearn.hmm import MultinomialHMM as CategoricalHMM   # older versions

    n_obs = emission_probs.shape[1]   # total discretisation points (e.g. 5000)

    model = CategoricalHMM(
        n_components=n_states,
        n_features=n_obs,             # must be explicit in hmmlearn ≥ 0.3
        n_iter=max_iter,
        tol=1e-6,
        verbose=verbose,
        params="ste",                 # update start, trans, emission
        init_params="",               # we supply all initial values manually
    )

    model.startprob_    = np.ones(n_states) / n_states
    model.transmat_     = np.ones((n_states, n_states)) / n_states
    model.emissionprob_ = emission_probs

    # hmmlearn expects 0-based observations, shape (n_total_obs, 1)
    X       = (seqs.flatten() - 1).reshape(-1, 1)
    lengths = [seqs.shape[1]] * seqs.shape[0]

    model.fit(X, lengths)
    return model


# ─────────────────────────────────────────────
# PREDICTION  (efficient forward pass)
# ─────────────────────────────────────────────

def predict_one(window_0based: np.ndarray,
                transmat: np.ndarray,
                emissionprob: np.ndarray) -> int:
    """
    Given a window of (latency-1) 0-based observations, predict the next one.

    Algorithm (mirrors hmmPredictObservation.m with possibleObservations set):
      • Run the scaled forward algorithm on the window → α_{T-1}
      • Extend one step: α_T(s) ∝ Σ_{s'} α_{T-1}(s') · A[s',s] · B[s,c]
      • Vectorised over all candidates c at once via  B.T @ (α @ A)
      • If α collapses to zero, shrink the window and retry (dynamic window).

    Returns: 0-based best observation index, or -1 on failure.
    """
    win = window_0based.copy()

    while len(win) >= 1:
        n_states = transmat.shape[0]

        # ---- forward initialisation ----
        alpha = np.ones(n_states) / n_states * emissionprob[:, win[0]]
        s = alpha.sum()
        if s == 0:
            win = win[1:]
            continue
        alpha /= s

        # ---- forward recursion ----
        ok = True
        for obs in win[1:]:
            alpha = (alpha @ transmat) * emissionprob[:, obs]
            s = alpha.sum()
            if s == 0:
                ok = False
                break
            alpha /= s

        if ok:
            # ---- one-step extension for all candidates at once ----
            alpha_pred = alpha @ transmat            # (n_states,)
            scores = emissionprob.T @ alpha_pred     # (total_dp,)
            if scores.max() > 0:
                return int(np.argmax(scores))        # 0-based

        win = win[1:]   # shrink and retry

    return -1   # all windows failed


# ─────────────────────────────────────────────
# FULL PREDICTION LOOP
# ─────────────────────────────────────────────

def run_predictions(df: pd.DataFrame, model,
                    ec, eh, el, dp, latency: int,
                    pred_start_i: int,
                    pred_end_i: int | None = None):
    """
    Slide a window of (latency-1) bars through the prediction period and
    predict the closing price for the next bar.

    pred_end_i : exclusive end index (default: end of DataFrame).
                 Use this to cap the prediction window.
    Returns: (predicted_close, pred_length)
    """
    n            = len(df)
    pred_end_i   = pred_end_i if pred_end_i is not None else n
    pred_end_i   = min(pred_end_i, n)
    pred_length  = pred_end_i - pred_start_i
    transmat     = model.transmat_
    emitprob     = model.emissionprob_

    predicted_close = np.full(pred_length, np.nan)

    for i in range(pred_length):
        win_s  = pred_start_i - latency + i      # start of history window
        win_e  = pred_start_i - 2 + i            # last bar before prediction (inclusive)
        pred_i = win_e + 1                        # bar being predicted

        if win_s < 0 or pred_i >= n:
            continue

        win_df      = df.iloc[win_s : win_e + 1]
        fc, fh, fl  = compute_features(win_df)

        fc_d = matlab_discretize(fc, ec)
        fh_d = matlab_discretize(fh, eh)
        fl_d = matlab_discretize(fl, el)

        win_0 = np.array(
            [to1d(fc_d[j], fh_d[j], fl_d[j], dp[0], dp[1]) - 1
             for j in range(len(win_df))],
            dtype=np.int32,
        )

        best_0 = predict_one(win_0, transmat, emitprob)

        if best_0 >= 0:
            x, y, z = to3d(best_0 + 1, dp[0], dp[1])    # back to 1-based
            pred_fc = ec[x - 1]                           # left edge of bin
            predicted_close[i] = df["Open"].iat[pred_i] * (1.0 + pred_fc)

        pct = (i + 1) / pred_length * 100
        print(f"\r    {pct:5.1f}%  ({i+1}/{pred_length})", end="", flush=True)

    print()
    return predicted_close, pred_length


# ─────────────────────────────────────────────
# EVALUATION METRICS
# ─────────────────────────────────────────────

def evaluate(df: pd.DataFrame, predicted_close: np.ndarray,
             pred_start_i: int, pred_length: int):
    """Compute DPA (Directional Prediction Accuracy) and MAPE."""
    good = bad = invalid = 0
    mape = 0.0
    n    = len(df)

    for i in range(pred_length):
        pi = pred_start_i + i
        if pi >= n or np.isnan(predicted_close[i]):
            invalid += 1
            continue
        o, c, p = df["Open"].iat[pi], df["Close"].iat[pi], predicted_close[i]
        if np.sign(p - o) == np.sign(c - o):
            good += 1
        else:
            bad  += 1
        mape += abs((c - p) / c)

    total = good + bad
    dpa   = 100.0 * good / total if total > 0 else 0.0
    mape  = 100.0 * mape / total if total > 0 else 0.0
    return dpa, mape, good, bad, invalid


def simulate_investment(df: pd.DataFrame, predicted_close: np.ndarray,
                        pred_start_i: int, pred_length: int) -> np.ndarray:
    """
    Dummy-investor simulation: go long if predicted_close > open,
    go short if predicted_close < open, hold otherwise.
    """
    n   = len(df)
    cap = [df["Open"].iat[pred_start_i]]

    for i in range(pred_length):
        pi = pred_start_i + i
        if pi >= n or np.isnan(predicted_close[i]):
            cap.append(cap[-1])
            continue
        o, c = df["Open"].iat[pi], df["Close"].iat[pi]
        fc   = (c - o) / o
        if   predicted_close[i] > o:  cap.append(cap[-1] * (1.0 + fc))
        elif predicted_close[i] < o:  cap.append(cap[-1] * (1.0 - fc))
        else:                          cap.append(cap[-1])

    return np.array(cap)


# ─────────────────────────────────────────────
# MODEL PERSISTENCE
# ─────────────────────────────────────────────

def save_model(path: str, model, ec, eh, el):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"model": model, "ec": ec, "eh": eh, "el": el}, f)


def load_model(path: str):
    with open(path, "rb") as f:
        ck = pickle.load(f)
    return ck["model"], ck["ec"], ck["eh"], ck["el"]
