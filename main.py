#!/usr/bin/env python3
"""
main.py
=======
Entry point for the HMM stock market prediction system.
Mirrors the MATLAB  init.m + main.m  workflow from Catello et al. (arXiv:2310.03775).

Usage:
    python main.py                         # train + predict AAPL
    python main.py --stock IBM             # different ticker
    python main.py --no-train              # load saved model
    python main.py --start-pred 2022-01-03 # different prediction period
    python main.py --help
"""

import argparse
import sys
import os
import numpy as np
import pandas as pd

# ── resolve local module path ─────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from hmm_core import (
    download_data, compute_features,
    default_edges, dynamic_edges, matlab_discretize, obs_to_1d,
    init_emissions, build_sequences, train_hmm,
    run_predictions, evaluate, simulate_investment,
    save_model, load_model,
)
from hmm_plots import plot_results, plot_transition_matrix


# ─────────────────────────────────────────────
# DEFAULT CONFIGURATION  (mirrors init.m)
# ─────────────────────────────────────────────

DEFAULTS = dict(
    stock              = "IBM",
    train              = True,
    model_file         = "test models/hmm_model.pkl",
    shift_window_by_one= True,
    # Train immediately before the prediction window (paper best-practice).
    start_train        = "2003-02-10",
    end_train          = "2004-09-10",
    # Predict right after training ends; cap at pred_days trading days.
    start_pred         = "2004-09-13",
    pred_days          = 92,           # ~6 months; paper uses 70-130 days
    use_dynamic_edges  = True,
    dp                 = [50, 10, 10],  # discretisation points per feature
    n_states           = 4,
    n_mix              = 6,
    latency            = 10,
    max_iter           = 1000,
    save_fig           = True,
)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="HMM Stock Market Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                    # default: AAPL, train 2021-2023, predict 126 days
  python main.py --stock IBM                        # IBM with same window
  python main.py --start-train 2019-01-02 --end-train 2021-01-04 --start-pred 2021-01-04
  python main.py --pred-days 70                     # replicate paper's short test window
  python main.py --no-train                         # load saved model, skip retraining
        """
    )
    p.add_argument("--stock",        default=DEFAULTS["stock"])
    p.add_argument("--no-train",     dest="train", action="store_false",
                   help="Load saved model instead of retraining")
    p.add_argument("--model-file",   default=DEFAULTS["model_file"])
    p.add_argument("--start-train",  default=DEFAULTS["start_train"],
                   help="Training start date YYYY-MM-DD")
    p.add_argument("--end-train",    default=DEFAULTS["end_train"],
                   help="Training end date YYYY-MM-DD (also used as prediction start if --start-pred not set)")
    p.add_argument("--start-pred",   default=DEFAULTS["start_pred"],
                   help="Prediction start date YYYY-MM-DD")
    p.add_argument("--pred-days",    type=int, default=DEFAULTS["pred_days"],
                   help="Number of trading days to predict (default 126 ≈ 6 months). "
                        "Use 0 for all available data (not recommended).")
    p.add_argument("--states",       type=int, default=DEFAULTS["n_states"])
    p.add_argument("--mixtures",     type=int, default=DEFAULTS["n_mix"])
    p.add_argument("--latency",      type=int, default=DEFAULTS["latency"])
    p.add_argument("--max-iter",     type=int, default=DEFAULTS["max_iter"])
    p.add_argument("--dynamic-edges", action="store_true",
                   default=DEFAULTS["use_dynamic_edges"])
    p.add_argument("--no-save-fig",  dest="save_fig", action="store_false")
    p.set_defaults(train=True)
    return p.parse_args()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run(cfg: dict):
    sep = "─" * 54
    print(f"\n{sep}")
    print(f"  HMM Stock Market Prediction — {cfg['stock']}")
    print(f"{sep}")

    # ── 1. Data ───────────────────────────────────────────────────────
    print("\n[1/5]  Downloading OHLC data …")
    df = download_data(cfg["stock"])
    print(f"       {len(df):,} trading days  "
          f"({df.index[0].date()} → {df.index[-1].date()})")

    # ── 2. Bin edges ──────────────────────────────────────────────────
    dp   = cfg["dp"]
    if cfg["use_dynamic_edges"]:
        ts_i = df.index.searchsorted(pd.Timestamp(cfg["start_train"]))
        fc_all, fh_all, fl_all = compute_features(df.iloc[ts_i:])
        ec = dynamic_edges(fc_all, dp[0])
        eh = dynamic_edges(fh_all, dp[1])
        el = dynamic_edges(fl_all, dp[2])
        print("       Using dynamic bin edges.")
    else:
        ec, eh, el = default_edges(dp)
        print("       Using static bin edges (paper defaults).")

    # ── 3. Index helpers ──────────────────────────────────────────────
    def find_idx(date_str, side="left"):
        return df.index.searchsorted(pd.Timestamp(date_str), side=side)

    train_s = find_idx(cfg["start_train"])
    train_e = find_idx(cfg["end_train"], side="right") - 1
    pred_s  = find_idx(cfg["start_pred"])

    # ── Validate date ranges ──────────────────────────────────────────
    data_start, data_end = df.index[0].date(), df.index[-1].date()
    if train_e < train_s:
        raise ValueError(
            f"\nTraining range produced 0 rows.\n"
            f"  Requested: {cfg['start_train']} → {cfg['end_train']}\n"
            f"  Data available: {data_start} → {data_end}\n"
            f"  Make sure --start-train / --end-train fall within the available history."
        )
    if pred_s >= len(df):
        raise ValueError(
            f"\nPrediction start {cfg['start_pred']} is beyond available data ({data_end})."
        )

    # Cap prediction length
    avail_pred  = len(df) - pred_s
    pred_days   = cfg.get("pred_days", 126)
    if pred_days and pred_days > 0:
        pred_end_i = min(pred_s + pred_days, len(df))
    else:
        pred_end_i = len(df)
    capped_days = pred_end_i - pred_s

    print(f"\n       Train   : {df.index[train_s].date()} → {df.index[train_e].date()}"
          f"  ({train_e - train_s + 1} days)")
    print(f"       Predict : {df.index[pred_s].date()} → {df.index[pred_end_i-1].date()}"
          f"  ({capped_days} trading days)")
    if pred_days and avail_pred > capped_days:
        print(f"       Note: {avail_pred - capped_days} available days truncated "
              f"(use --pred-days 0 to predict all)")

    # ── 4. Train or load ──────────────────────────────────────────────
    if cfg["train"]:
        print("\n[2/5]  Computing training features …")
        df_train      = df.iloc[train_s : train_e + 1]
        fc, fh, fl    = compute_features(df_train)
        cont_obs      = np.column_stack([fc, fh, fl])

        fc_d = matlab_discretize(fc, ec)
        fh_d = matlab_discretize(fh, eh)
        fl_d = matlab_discretize(fl, el)
        obs_1d = obs_to_1d(fc_d, fh_d, fl_d, dp)

        print("\n[3/5]  Initialising emission probs from GMM …")
        emission_probs = init_emissions(
            cont_obs, dp, ec, eh, el,
            cfg["n_states"], cfg["n_mix"],
        )

        print(f"\n[4/5]  Training HMM  (states={cfg['n_states']}, "
              f"mix={cfg['n_mix']}, latency={cfg['latency']}, "
              f"max_iter={cfg['max_iter']}) …")
        seqs  = build_sequences(obs_1d, cfg["latency"], cfg["shift_window_by_one"])
        print(f"       {len(seqs)} training sequences of length {cfg['latency']}")
        model = train_hmm(seqs, cfg["n_states"], emission_probs, cfg["max_iter"], verbose=True)

        save_model(cfg["model_file"], model, ec, eh, el)
        print(f"       Model saved → {cfg['model_file']}")

    else:
        print("\n[2-4/5]  Loading saved model …")
        model, ec, eh, el = load_model(cfg["model_file"])
        print(f"         Loaded from {cfg['model_file']}")

    # ── 5. Predict ────────────────────────────────────────────────────
    print("\n[5/5]  Running predictions …")
    # Pass the (possibly truncated) end index so run_predictions only
    # iterates over the capped window.
    predicted_close, pred_length = run_predictions(
        df, model, ec, eh, el, dp, cfg["latency"], pred_s,
        pred_end_i=pred_end_i,
    )

    dpa, mape, good, bad, invalid = evaluate(df, predicted_close, pred_s, pred_length)
    sim = simulate_investment(df, predicted_close, pred_s, pred_length)

    # ── Results summary ───────────────────────────────────────────────
    total  = good + bad
    pct_r  = (sim[-1] / sim[0] - 1) * 100
    bh_ret = (df["Close"].iat[pred_s + pred_length - 1] / df["Close"].iat[pred_s] - 1) * 100

    print(f"\n{sep}")
    print(f"  RESULTS  ({cfg['stock']})")
    print(sep)
    print(f"  Prediction period   : {df.index[pred_s].date()} → {df.index[pred_s+pred_length-1].date()}")
    print(f"  Total predictions   : {total} / {pred_length}")
    print(f"  Correct direction   : {good}  ({good/total*100:.2f}%)")
    print(f"  Wrong  direction    : {bad}   ({bad/total*100:.2f}%)")
    print(f"  Invalid (NaN)       : {invalid}")
    print(f"  DPA                 : {dpa:.2f}%")
    print(f"  MAPE                : {mape:.2f}%")
    print(f"  Portfolio return    : {pct_r:+.2f}%")
    print(f"  Buy-and-hold return : {bh_ret:+.2f}%")
    print(sep)

    # ── Plots ─────────────────────────────────────────────────────────
    fig_main = plot_results(
        df, predicted_close, sim, pred_s, pred_length,
        cfg["stock"], dpa, mape,
    )
    fig_trans = plot_transition_matrix(model.transmat_, cfg["stock"])

    if cfg["save_fig"]:
        fig_main.savefig(f"figures/{cfg['stock']}_predictions.png", dpi=150, bbox_inches="tight")
        fig_trans.savefig(f"figures/{cfg['stock']}_transmat.png",   dpi=150, bbox_inches="tight")
        print(f"  Charts saved → {cfg['stock']}_predictions.png, {cfg['stock']}_transmat.png")

    return {
        "model"           : model,
        "predicted_close" : predicted_close,
        "sim"             : sim,
        "dpa"             : dpa,
        "mape"            : mape,
        "good"            : good,
        "bad"             : bad,
        "invalid"         : invalid,
    }


if __name__ == "__main__":
    args = parse_args()
    cfg = {
        "stock"              : args.stock,
        "train"              : args.train,
        "model_file"         : args.model_file,
        "shift_window_by_one": DEFAULTS["shift_window_by_one"],
        "start_train"        : args.start_train,
        "end_train"          : args.end_train,
        "start_pred"         : args.start_pred,
        "pred_days"          : args.pred_days,
        "use_dynamic_edges"  : args.dynamic_edges,
        "dp"                 : DEFAULTS["dp"],
        "n_states"           : args.states,
        "n_mix"              : args.mixtures,
        "latency"            : args.latency,
        "max_iter"           : args.max_iter,
        "save_fig"           : args.save_fig,
    }
    run(cfg)
