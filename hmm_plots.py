"""
hmm_plots.py
============
Visualisation helpers — mirrors MATLAB figure logic from main.m.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


# ─────────────────────────────────────────────
# CANDLESTICK  (mirrors RG_candle.m)
# ─────────────────────────────────────────────

def plot_candlestick(ax, df_slice: pd.DataFrame, width_frac: float = 0.6):
    """Draw OHLC candlestick bars on *ax*."""
    dates = np.arange(len(df_slice))
    date_labels = df_slice.index

    for i, (_, row) in enumerate(df_slice.iterrows()):
        color = "#2ecc71" if row["Close"] >= row["Open"] else "#e74c3c"
        # High-Low wick
        ax.plot([i, i], [row["Low"], row["High"]], color="black", lw=0.8, zorder=2)
        # Open-Close body
        body_bot = min(row["Open"], row["Close"])
        body_top = max(row["Open"], row["Close"])
        ax.bar(i, body_top - body_bot, bottom=body_bot,
               color=color, edgecolor="black", linewidth=0.4,
               width=width_frac, zorder=3)

    # X-axis ticks: show ~8 evenly-spaced dates
    n = len(df_slice)
    step = max(1, n // 8)
    tick_pos = np.arange(0, n, step)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([date_labels[k].strftime("%Y-%m") for k in tick_pos],
                       rotation=30, ha="right", fontsize=8)


# ─────────────────────────────────────────────
# MAIN RESULTS FIGURE
# ─────────────────────────────────────────────

def plot_results(df: pd.DataFrame,
                 predicted_close: np.ndarray,
                 sim: np.ndarray,
                 pred_start_i: int,
                 pred_length: int,
                 stock: str,
                 dpa: float,
                 mape: float,
                 show_candlestick: bool = False) -> plt.Figure:
    """
    Two-panel figure:
      Top   : actual close price + colour-coded predictions
              (green = correct direction, red = wrong direction)
      Bottom: dummy-investor portfolio value
    """
    n  = len(df)
    end_i = min(pred_start_i + pred_length, n)
    df_pred = df.iloc[pred_start_i:end_i]

    actual_close = df["Close"].iloc[pred_start_i:end_i].values
    actual_open  = df["Open"].iloc[pred_start_i:end_i].values
    pc           = predicted_close[:end_i - pred_start_i]

    good_mask = np.array([
        not np.isnan(pc[i]) and
        np.sign(pc[i] - actual_open[i]) == np.sign(actual_close[i] - actual_open[i])
        for i in range(len(pc))
    ])
    bad_mask = ~good_mask & ~np.isnan(pc)

    dates = df_pred.index

    fig = plt.figure(figsize=(15, 9))
    gs  = GridSpec(2, 1, figure=fig, height_ratios=[3, 1], hspace=0.08)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    # ── Price panel ───────────────────────────────────────────────────
    if show_candlestick:
        plot_candlestick(ax1, df_pred)
        x_vals = np.arange(len(df_pred))
        if good_mask.any():
            ax1.scatter(x_vals[good_mask], pc[good_mask],
                        c="#27ae60", s=50, zorder=5, label="Correct direction")
        if bad_mask.any():
            ax1.scatter(x_vals[bad_mask],  pc[bad_mask],
                        c="#c0392b", s=50, zorder=5, label="Wrong direction")
    else:
        ax1.plot(dates, actual_close, color="#2980b9", lw=1.2, label="Actual Close", zorder=2)
        if good_mask.any():
            ax1.scatter(dates[good_mask], pc[good_mask],
                        c="#27ae60", s=45, zorder=4, label="Correct direction")
        if bad_mask.any():
            ax1.scatter(dates[bad_mask], pc[bad_mask],
                        c="#c0392b", s=45, zorder=4, label="Wrong direction")

    ax1.set_ylabel("Price (USD)", fontsize=11)
    ax1.set_title(
        f"{stock}  —  HMM Prediction    "
        f"DPA: {dpa:.2f}%   MAPE: {mape:.2f}%",
        fontsize=13, fontweight="bold",
    )
    ax1.legend(fontsize=9, loc="upper left")
    ax1.grid(True, alpha=0.25)
    plt.setp(ax1.get_xticklabels(), visible=False)

    # ── Portfolio panel ────────────────────────────────────────────────
    sim_len  = len(sim)
    pct_gain = (sim[-1] / sim[0] - 1) * 100
    stock_ret = (actual_close[-1] / actual_close[0] - 1) * 100

    # Align simulation dates (one extra bar at the end)
    if sim_len <= len(dates):
        ax2.plot(dates[:sim_len], sim, color="#2c3e50", lw=1.4, label="Portfolio")
    else:
        ax2.plot(dates, sim[:len(dates)], color="#2c3e50", lw=1.4, label="Portfolio")
    ax2.axhline(sim[0], ls="--", color="#7f8c8d", lw=0.8)

    # Overlay buy-hold reference
    bh = actual_close / actual_close[0] * sim[0]
    ax2.plot(dates, bh, color="#e67e22", lw=0.9, ls="--",
             label=f"Buy & Hold ({stock_ret:+.1f}%)")

    ax2.set_ylabel(f"Capital\n({pct_gain:+.1f}%)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.legend(fontsize=9, loc="upper left")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# TRANSITION-MATRIX HEATMAP
# ─────────────────────────────────────────────

def plot_transition_matrix(transmat: np.ndarray, stock: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(transmat, cmap="Blues", vmin=0, vmax=1)
    n = transmat.shape[0]
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{transmat[i, j]:.2f}",
                    ha="center", va="center", fontsize=10,
                    color="white" if transmat[i, j] > 0.5 else "black")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"S{k+1}" for k in range(n)])
    ax.set_yticklabels([f"S{k+1}" for k in range(n)])
    ax.set_xlabel("To state")
    ax.set_ylabel("From state")
    ax.set_title(f"{stock} — Learned Transition Matrix")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig
