# Hands-on Time Series Analysis and Forecasting Book (2nd Edition)

*A Practical Guide from Classical Models to Deep Learning and Generative AI, with Industry Projects* · by Youssef Hosni
(To Data & Beyond)

<p align="center">
  <img src="assets/front-cover.jpg" alt="Front cover of Hands-on Time Series Analysis and Forecasting, 2nd Edition" width="45%">
  &nbsp;
  <img src="assets/back-cover.jpg" alt="Back cover of Hands-on Time Series Analysis and Forecasting, 2nd Edition" width="45%">
</p>

> **More at [To Data & Beyond](https://todatabeyond.com)**: [articles](https://todatabeyond.com/blog), [books](https://todatabeyond.com/books) and [courses](https://todatabeyond.com/courses) on AI, LLMs and data science from the author of this repository. This book has its own page there: [Hands-on Time Series Analysis and Forecasting](https://todatabeyond.com/books/hands-on-time-series-analysis-and-forecasting).

Time series data is one of the most common data types in the industry, and you will probably be working with it in
your career. This repository has every notebook, script and dataset of the book, one folder per chapter. Every listing
in the book was run before it was printed; `outputs/` holds those runs, so you can compare yours against them.

The examples use open data from industry: the hourly electricity load of Finland and Germany with the weather, the
sales of 50,000 store products (FreshRetailNet-50K), jet engine sensors (NASA C-MAPSS), machine and pump sensors (NAB,
SKAB), car parts sales and more. `data/DATASETS.md` lists the source and license of each one.

| Folder | Chapter |
|---|---|
| `ch01/` | 1. Manipulating Time Series Data |
| `ch02/` | 2. Visualizing Time Series Data |
| `ch03/` | 3. Time Series Data Analysis |
| `ch04/` | 4. Forecasting Basics: Baselines, Metrics and Backtesting |
| `ch05/` | 5. Time Series Forecasting with ARIMA and Exponential Smoothing |
| `ch06/` | 6. Time Series Forecasting with Machine Learning |
| `ch07/` | 7. Gradient Boosting, Global Models and Probabilistic Forecasting |
| `ch08/` | 8. Neural Networks, CNNs and RNNs with PyTorch |
| `ch09/` | 9. Attention, Transformers and Modern Neural Forecasters |
| `ch10/` | 10. Large Language Models and Time Series Foundation Models (`moirai/`: Moirai 2.0 in its own environment) |
| `ch11/` | 11. Synthetic Time Series and AI Agents |
| `ch12/` | 12. Anomaly Detection and Predictive Maintenance (`aeon/`: MiniRocket in its own environment) |
| `ch13/` | 13. Many Series: Hierarchical and Intermittent Demand |
| `ch14/` | 14. Taking Forecasts to Production (scripts: the forecaster, the daily job, the monitor, a FastAPI service and its Dockerfile) |
| `ch15/` | 15. Two Industry Projects: Retail Demand and Energy with Weather |

Chapters with several parts have one notebook per part (`ch08/ch08-1.ipynb` to `ch08-3.ipynb`). `exercises/` holds
the answer to each exercise, and `data/` the datasets with `get_data.py`, the script that downloads them.

## Run a chapter

The repository uses [uv](https://docs.astral.sh/uv/), which installs Python 3.13 and the exact package versions of
`uv.lock`:

```bash
git clone https://github.com/To-Data-Beyond/Hands-On-Time-Series-Analysis-with-Python-Book
cd Hands-On-Time-Series-Analysis-with-Python-Book
uv sync
uv run python data/get_data.py freshretailnet cmapss skab carparts
uv run jupyter lab
```

Four datasets are not stored here, because they are large or their license doesn't allow it: the `get_data.py` line
downloads them. Chapters 10 and 11 call the Claude API: put your key in a `.env` file as `ANTHROPIC_API_KEY=...`
(it is ignored by git). Appendix A of the book walks through the setup.

## Versions

Run in November and December 2026 on Python 3.13 with pandas 2.3, statsmodels 0.15, scikit-learn 1.9,
LightGBM 4.7, the Nixtla libraries (StatsForecast, MLForecast, NeuralForecast), PyTorch 2.15 on CPU, Chronos-2,
TimesFM and the Claude Agent SDK. Everything is pinned in `uv.lock`, so the examples keep working when new versions
come out.

## The first edition

The code of the first edition (*Hands-On Time Series Analysis with Python*) is on the
[`edition-1`](../../tree/edition-1) branch.

## License

The code is MIT, see `LICENSE`. The datasets keep their own licenses, listed in `data/DATASETS.md`.
