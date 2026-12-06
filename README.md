# Household Electricity Demand Forecasting

## 1. Project Aim

This project explores different approaches to forecasting household electricity demand over the next 24 hours. The main aim is to understand household consumption patterns and investigate whether advanced forecasting models offer meaningful improvements over simple benchmark methods.

The analysis was carried out in Python using Google Colab as part of Assignment 2: Time Series Forecasting.

## 2. Dataset

The project uses the Individual Household Electric Power Consumption dataset from the UCI Machine Learning Repository.

| Dataset information | Details |
|---|---|
| Original observations | 2,075,259 |
| Original frequency | One minute |
| Analysis frequency | Hourly |
| Hourly observations | 34,587 |
| Target variable | Global_active_power |
| Unit | Kilowatts (kW) |
| Data period | December 2006 – November 2010 |

Dataset source:

https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

The notebook includes data downloading, missing-value analysis, hourly aggregation and historical imputation.

## 3. Forecasting Task

The objective is to forecast hourly household electricity demand for the next 24 hours.

A common 14-day test period containing 336 hourly observations is used to compare the models. This follows the assignment's feature-based forecasting task and allows a consistent comparison across model families.

Forecasts are generated using a rolling daily forecasting approach.

## 4. Exploratory Analysis and Stationarity

The exploratory analysis investigates household electricity consumption patterns, daily and weekly seasonality, trends and temporal dependence.

The analysis includes:

- Time series visualisation and seasonal decomposition
- Augmented Dickey-Fuller (ADF) test
- KPSS stationarity test
- Autocorrelation function (ACF)
- Partial autocorrelation function (PACF)
- Ordinary and seasonal differencing

These findings help guide the selection of forecasting models.

## 5. Forecasting Models

### Benchmark Models

- Mean forecast
- Naive forecast
- Daily seasonal naive
- Weekly seasonal naive
- Drift forecast

### Statistical Models

ARIMA, SARIMA and SARIMAX models are investigated using parameter searches, AIC, validation performance and residual diagnostics.

### Feature-Based Models

XGBoost models are developed using different combinations of calendar features, historical demand, rolling statistics and measured electrical variables.

### Foundation Model

The pretrained Chronos-Bolt-Small model is used for zero-shot forecasting without dataset-specific fine-tuning.

## 6. Feature Engineering

The analysis investigates three main feature groups:

- Calendar features, including hour, day of the week, month and weekend indicators.
- Historical demand features, including lagged observations and rolling statistics.
- Measured electrical variables, including Global_reactive_power, Voltage and Global_intensity.

Historical features are constructed to respect the information available at each forecast origin.

## 7. Evaluation Metrics

Model performance is assessed using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Symmetric Mean Absolute Percentage Error (sMAPE)
- Mean forecast error (Bias)

The analysis also considers residual behaviour, prediction intervals, peak-demand forecasting and computational cost.

## 8. Main Findings

| Model | Test RMSE (kW) |
|---|---:|
| Weekly Seasonal Naive | 0.8325 |
| SARIMA | 0.6310 |
| SARIMAX | 0.6354 |
| XGBoost Lags | 0.6473
