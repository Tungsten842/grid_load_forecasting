# Probabilistic Smart Meter Load Forecasting

Global probabilistic day-ahead (48 half-hour steps) electricity load forecasting on UK smart meter feeder data (**Weave Energy**), enriched with **Meteostat** weather observations. This project introduces a custom **TiDE-based Neural Network (`LoadForecaster`)** trained with Pinball Loss for the `0.1`, `0.5`, and `0.9` quantiles, benchmarked against a feature-engineered **Multi-Quantile LightGBM baseline**.

In both cases, a **single global model** is trained across all feeders rather than fitting separate local models per meter or feeder. Sharing parameters across thousands of time series allows each model to learn common daily and seasonal load dynamics and perform **zero-shot forecasting** on completely unseen feeders (`test_unseen`).

---

## Evaluation Results

Lower **Pinball Loss** is better. Both global models generalize well to zero-shot feeders (`test_unseen`), with the **TiDE-based `LoadForecaster`** outperforming the **LightGBM baseline** by ~16% across all quantiles on both splits.

| Model | Split | Mean Pinball Loss | `q = 0.1` | `q = 0.5` | `q = 0.9` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LoadForecaster (TiDE-based NN)** | `test` | **14.44** | **7.73** | **22.37** | **13.20** |
| **MultiQuantileLGBM (Baseline)** | `test` | 17.26 | 8.81 | 26.27 | 16.69 |
| **LoadForecaster (TiDE-based NN)** | `test_unseen` *(zero-shot)* | **14.59** | **7.84** | **22.62** | **13.31** |
| **MultiQuantileLGBM (Baseline)** | `test_unseen` *(zero-shot)* | 17.40 | 8.94 | 26.59 | 16.67 |

### Forecast Comparisons

Both models predict 24 hours ahead (48 × 30-minute intervals) with a 24-hour gap after a 14-day historical context window, outputting median forecasts alongside 80% prediction intervals (`q=0.1` to `q=0.9`).

![Forecast Comparison 1](assets/forecast1.png)
![Forecast Comparison 2](assets/forecast2.png)

### Horizon Pinball Loss

Mean Pinball Loss across the 48 half-hour steps (`0`–`47`) on the `test` split:

| LoadForecaster (TiDE-based NN) | MultiQuantileLGBM (Baseline) |
| :---: | :---: |
| ![TiDE-based Neural Network Horizon Pinball Loss](assets/horizon_loss_nn.png) | ![LightGBM Horizon Pinball Loss](assets/horizon_loss_lightgbm.png) |

---

## Pipeline & Architecture

### 1. Data Ingestion & Preprocessing
* **Smart Meter Data (`src/download_dataset.py`):** Downloads parquet files from the public `weave.energy` S3 bucket (`smart-meter/`) and Meteostat hourly weather data + station metadata into `./original_dataset`.
* **Cleaning & Weather Join (`src/preprocess_dataset.py`):**
  * Computes `mean_consumption_per_meter` (`total_consumption_active_import / aggregated_device_count_active`) and removes feeders with invalid coordinates or consumption spikes (`> 20,000`).
  * Matches each feeder to its nearest Meteostat station via `cKDTree` and upsamples `temperature` and `humidity` to 30-minute intervals via linear interpolation.
* **Leakage-Free Splitting (`./dataset/`):**
  * **Zero-shot holdout (`test_unseen.parquet`):** 5% of feeders held out completely by hashed ID.
  * **Temporal split:** Remaining feeders split at the 80th and 90th timestamp percentiles into `train.parquet`, `val.parquet`, and `test.parquet`, with a **14-day buffer** before validation and test splits.

### 2. Windowing Setup
Defined in `src/load_forecaster.py` (30-minute resolution):
* **Input Window:** `672` steps (14 days)
* **Gap Window:** `48` steps (1 day)
* **Output Window:** `48` steps (1 day)

### 3. Model Architectures
* **TiDE-based Custom Neural Network (`LoadForecaster` in `src/load_forecaster.py`, trained via `src/train_nn.py`):**
  * Custom TiDE-inspired residual MLP encoder-decoder with a per-step temporal decoder (`ResBlock` layers + LayerNorm) and per-window mean/std normalization.
  * Consumes the endogenous consumption series (`mean_consumption_per_meter`) and predicts all 48 × 3 quantile values jointly.
  * Trained in `bfloat16` mixed precision with `Adam`, `PinballLoss`, early stopping, and a streaming Polars-backed `IterableDataset` (`RandomWindowDataset`).
* **LightGBM Baseline (`MultiQuantileLGBM` in `src/train_tree.py`):**
  * Trains global LightGBM quantile regressors (`0.1`, `0.5`, `0.9`) pooled across all feeders using GOSS sampling and saves the trained ensemble to `lgb_model.pkl`.
  * Uses engineered features: weather derivatives (`dew_point`, `feels_like_temp`), calendar & cyclic encodings (`sin/cos` daily and annual), multi-day lags (`2d`, `3d`, `7d`, `8d`, `14d`), lag differences, and 7-day rolling mean/std.

### 4. Experiment Tracking & Visualization
* **MLflow:** Logs hyperparameters, training/validation/test pinball losses per quantile, per-horizon test pinball loss (`horizon_test_pinball_loss_mean`), LightGBM feature importance plots, and serialized models.
* **Streamlit Dashboard (`src/visualize.py`):** Evaluates `lgb_model.pkl` side-by-side against the latest MLflow-logged PyTorch model on `dataset/test.parquet` using interactive Plotly quantile band charts.

---

## Project Structure

```text
├── src/
│   ├── download_dataset.py          # Downloads Weave S3 data & Meteostat weather files
│   ├── preprocess_dataset.py        # Cleans data, joins weather stations, writes splits
│   ├── load_forecaster.py           # Window constants & TiDE-based PyTorch model definitions
│   ├── train_nn.py                  # PyTorch training loop & MLflow logging
│   ├── train_tree.py                # Feature engineering & LightGBM baseline training
│   └── visualize.py                 # Streamlit + Plotly forecast evaluation dashboard
├── lgb_model.pkl                    # Saved MultiQuantileLGBM baseline model
├── mlflow.db                        # MLflow tracking database
├── model.pt                         # Exported PyTorch model weights
├── pyproject.toml                   # Project configuration & dependencies
└── uv.lock                          # Locked dependency versions
```

---

## Setup & Usage

Run all commands from the project root using [`uv`](https://docs.astral.sh/uv/):

1. **Install dependencies:**
   ```bash
   uv sync --extra cuda
   ```

2. **Download & preprocess the dataset:**
   ```bash
   uv run python src/download_dataset.py
   uv run python src/preprocess_dataset.py
   ```

3. **Train the models:**
   ```bash
   uv run python src/train_tree.py
   uv run python src/train_nn.py LoadForecaster
   ```

4. **Launch the evaluation dashboard:**
   ```bash
   uv run streamlit run src/visualize.py
   ```

5. **Inspect MLflow experiments (optional):**
   ```bash
   uv run mlflow server
   ```
