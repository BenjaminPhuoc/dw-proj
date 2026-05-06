# Stock Market State Prediction System
### Using Hidden Markov Models

A Python reimplementation of the stock market prediction system from Catello et al. (2023),
adapted as a Decision Support System for a quantitative trading context.

Reference paper: *Hidden Markov Models for Stock Market Prediction*, Catello et al., arXiv:2310.03775

---

## Requirements

**Python version:** 3.13.12

Install all dependencies with:


```
pip install -r requirements.txt
```

---

## Project Structure

```
.
├── app.py                    # Streamlit web application
├── hmm_core.py               # Core HMM logic: data, training, prediction, evaluation
├── hmm_plots.py              # Matplotlib plotting utilities
├── main.py                   # CLI entry point for training and prediction
├── requirements.txt          # Python dependencies
├── grid_search_results.csv   # Full grid search results (162 configurations)
├── models/                   # Saved pre-trained models for the application
├── test models/              # Models produced by running main.py
└── figures/                  # Charts produced by running main.py
```

---

## Training and Testing the HMM

`main.py` trains an HMM on a specified stock and date range, runs predictions on a test window, evaluates performance, and saves charts and the trained model.

**Basic usage:**

```
python main.py
```

This runs the default configuration: IBM, trained on 2003-02-10 to 2004-09-10, predicting 92 trading days from 2004-09-13.

**Full list of options:**

| Option | Default | Description |
|---|---|---|
| `--stock` | IBM | Ticker symbol |
| `--start-train` | 2003-02-10 | Training start date (YYYY-MM-DD) |
| `--end-train` | 2004-09-10 | Training end date (YYYY-MM-DD) |
| `--start-pred` | 2004-09-13 | Prediction start date (YYYY-MM-DD) |
| `--pred-days` | 92 | Number of trading days to predict. Use 0 for all available. |
| `--states` | 4 | Number of hidden states |
| `--mixtures` | 6 | Number of GMM mixture components per state |
| `--latency` | 10 | Sequence length (days per training window) |
| `--max-iter` | 1000 | Maximum Baum-Welch iterations |
| `--dynamic-edges` | False | Use dynamic bin edges fitted to training data |
| `--no-train` | - | Skip training and load model from `--model-file` |
| `--model-file` | test models/ hmm_model.pkl | Path to save or load the model |
| `--no-save-fig` | - | Skip saving charts |

**Outputs:**

- Trained model saved to `test models/`
- Prediction charts saved to `figures/`

**Evaluation metrics:**

- **DPA (Directional Prediction Accuracy)**: percentage of predictions where the model
  correctly predicted whether the closing price would be above or below the opening price. This is the primary metric for trading usefulness.
- **MAPE (Mean Absolute Percentage Error)**: average magnitude error between predicted and actual closing prices.

---

## Interactive Application

The application provides a live trading signal for the next session based on the most recent available market data covering AAPL, MSFT, and JPM, using models pre-trained on the 2024-2026 window.

```
streamlit run app.py
```

The application opens in the browser at `http://localhost:8501`.

**Application layout:**

- Sidebar: stock selector (AAPL, MSFT, JPM), active model configuration and validated
  performance metrics, date range selector for the explorer.
- Market Explorer tab: interactive OHLC candlestick chart, HMM input feature plots
  (fracChange, fracHigh, fracLow), rolling volatility, and feature statistics
  for the selected date range.
- Trading Signal tab: runs the HMM forward algorithm on the last 9 trading days
  and predicts the direction of the next session. Output is BUY, SELL, or HOLD
  with the signal date, next session date, last close, and predicted move percentage.

**Application models:**

| Stock | Training period | States | Mix | Edges | DPA | MAPE |
|---|---|---|---|---|---|---|
| AAPL | 2024-01-02 to 2026-01-02 | 5 | 6 | Dynamic | 50.62% | 1.70% |
| MSFT | 2024-01-02 to 2026-01-02 | 5 | 4 | Static | 47.37% | 1.99% |
| JPM  | 2024-01-02 to 2026-01-02 | 4 | 4 | Dynamic | 59.74% | 1.75% |

DPA and MAPE are measured on a 92-trading-day test window immediately following
the training period.

---

## Grid Search

**Search space:**

| Parameter | Values searched |
|---|---|
| Stocks | AAPL, MSFT, JPM |
| Training windows | 2022-2024, 2023-2025, 2024-2026 |
| Hidden states | 3, 4, 5 |
| GMM mixtures | 4, 5, 6 |
| Bin edges | Static, Dynamic |

Fixed parameters: latency = 10, shift window by one = True, prediction window = 92 days,
max iterations = 1000, HMM tolerance = 1e-6.

Total configurations: 162 (3 stocks x 3 windows x 3 states x 3 mixtures x 2 edge types).

**Results summary (`grid_search_results.csv` columns):**

| Column | Description |
|---|---|
| stock | Ticker symbol |
| start_train / end_train | Training period |
| start_pred | Prediction start date |
| pred_days | Actual number of prediction days |
| n_states / n_mix | Model architecture |
| use_dynamic_edges | Whether dynamic bin edges were used |
| total_preds | Valid predictions (non-NaN) |
| invalid | Predictions that failed (forward algorithm collapsed) |
| dpa | Directional Prediction Accuracy (%) |
| mape | Mean Absolute Percentage Error (%) |
| portfolio_ret | Return of the dummy investor strategy (%) |
| bh_ret | Buy-and-hold return over the same period (%) |

**Top results from the grid search:**

| Stock | Train window | States | Mix | Edges | DPA | MAPE |
|---|---|---|---|---|---|---|
| JPM  | 2024-2026 | 4 | 4 | Dynamic | 59.74% | 1.75% |
| MSFT | 2022-2024 | 4 | 6 | Dynamic | 58.89% | 1.52% |
| AAPL | 2023-2025 | 3 | 6 | Static  | 56.00% | 2.06% |

---