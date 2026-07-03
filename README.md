# Multi-Agent Forecasting

A multi-agent system that forecasts daily **S&P 500 (SPY)** returns. Four specialist agents — each a self-contained forecaster with a uniform `fit` / `predict` interface — make daily predictions, and a game-theoretic referee (the **Hedge algorithm**) combines them, re-weighting each agent live based on its unfolding track record.

## How it works

```
                ┌─────────────────┐
  SPY & VIX  →  │    Feature      │ →  log returns, lags, rolling stats,
  (yfinance)    │  Engineering    │    RSI, MACD, Bollinger width, VIX
                └────────┬────────┘
                         │
      ┌──────────┬───────┴────┬─────────────┐
      ▼          ▼            ▼             ▼
   Trend      Momentum    Volatility     Sequence
   Agent       Agent        Agent       Agent (LSTM)
      │          │            │             │
      └──────────┴─────┬──────┴─────────────┘
                       ▼
              Hedge Aggregator        ←  exponential-weights referee
                       ▼
           Combined next-day forecast
```

### The agents

| Agent | Model | Speciality |
|---|---|---|
| **Trend** | LinearRegression + DeterministicProcess / CalendarFourier | Slow directional drift & annual seasonality, from the date index alone |
| **Momentum** | XGBRegressor | Short-term serial dependence: lag features, rolling stats, RSI, MACD |
| **Volatility** | XGBRegressor | Turbulent regimes: Bollinger width, realized volatility, VIX |
| **Sequence** | LSTM (PyTorch) | Learns its own temporal features from raw 30-day return windows |

### The referee

The **Hedge algorithm** (multiplicative weights) keeps a weight on every agent. Each day, after the truth is revealed, every agent's weight is multiplied by `exp(-η · loss)` and renormalised — accurate agents gain influence, inaccurate ones fade. Includes regret analysis against the best agent in hindsight, tuning of the learning rate η, and a **Fixed-Share** variant that stays adaptive when the best agent changes across market regimes.

## Repository structure

```
├── notebooks/    # Completed assignment notebooks (my solutions)
├── questions/    # Original assignment handouts
└── resources/    # Weekly readings, study guides, project overview
```

## Weekly progression

| Week | Notebook | Topics |
|---|---|---|
| 0 | [week0_numpy_pandas_basics](notebooks/week0_numpy_pandas_basics.ipynb) | NumPy & Pandas fundamentals |
| 1 | [week1_time_series_foundations](notebooks/week1_time_series_foundations.ipynb) | Datetime indexing, resampling, rolling windows, decomposition, stationarity |
| 2 | [week2_ml_for_forecasting](notebooks/week2_ml_for_forecasting.ipynb) | Trend modelling, Fourier seasonality, lag features, gradient boosting, backtesting |
| 3.1 | [week3_1_financial_features](notebooks/week3_1_financial_features.ipynb) | SPY/VIX market data, log returns, technical indicators, the feature matrix |
| 3.2 | *in progress* | `BaseAgent` interface; Trend, Momentum & Volatility agents ([handout](questions/week3_2_agent_framework.ipynb)) |
| 3.3 | [week3_3_lstm_sequence_agent](notebooks/week3_3_lstm_sequence_agent.ipynb) | Sliding windows, LSTMs in PyTorch, the Sequence agent |
| 4.1 | [week4_1_hedge_aggregation](notebooks/week4_1_hedge_aggregation.ipynb) | Hedge algorithm, regret & optimal η, Fixed-Share, comparison vs equal-weight baseline |

Supplementary reading for each week is in [`resources/`](resources/), and lecture/video links are in [`resources/video_links.md`](resources/video_links.md).

## Tech stack

Python · NumPy · Pandas · Matplotlib · statsmodels · scikit-learn · XGBoost · PyTorch · yfinance

## Running the notebooks

```bash
pip install numpy pandas matplotlib statsmodels scikit-learn xgboost torch yfinance
jupyter notebook
```

Market data is downloaded live via `yfinance`, so no datasets need to be checked in. The notebooks also run on Google Colab.

## Author

**Harshwardhan Giri Goswami**
B.Tech Aerospace Engineering, IIT Kanpur
