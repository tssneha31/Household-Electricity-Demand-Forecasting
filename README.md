# Household Electricity Demand Forecasting
## Download Experimental Outputs

The complete experimental outputs are available in the GitHub release (v1.0.0). The archive contains 329 files, including forecast results, evaluation metrics, diagnostic analyses, prediction intervals and visualisations.

[Download Forecasting Outputs (ZIP)](https://github.com/tssneha31/Household-Electricity-Demand-Forecasting/releases/download/v1.0.0/forecasting_outputs.zip)

[View GitHub Release](https://github.com/tssneha31/Household-Electricity-Demand-Forecasting/releases/tag/v1.0.0)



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
| XGBoost Lags | 0.6473 |
| Chronos-Bolt-Small | 0.6270 |

Weekly seasonal naive was the strongest benchmark, highlighting the importance of weekly household consumption patterns.

Chronos achieved the lowest observed test RMSE. However, its improvement over SARIMA was small, suggesting that simpler statistical models remain competitive for practical forecasting.

## 9. Data Leakage and Forecast Realism

Calendar variables are known in advance, while future measured electrical variables are generally unavailable at the forecast origin.

Models using realised future electrical measurements are therefore treated as conditional forecasts and excluded from the main operational model ranking.

Training, validation and test periods are separated chronologically.

## 10. Repository Structure

The project is organised around a single Google Colab notebook containing the complete analysis, reusable functions, explanations and forecasting results.

The planned repository contents are:

- README.md — project documentation
- Household_Electricity_Demand_Forecasting.ipynb — main analysis notebook
- requirements.txt — Python dependencies
- .gitignore — excluded files
- Generated outputs — forecasting results, evaluation metrics and figures

Large raw datasets and model checkpoints are not intended to be committed to GitHub.

## 11. Installation and Running the Analysis

The notebook was developed using Google Colab.

The intended execution procedure is:

1. Open the main notebook in Google Colab.
2. Install the required Python dependencies.
3. Run the notebook cells in sequential order.
4. Download and prepare the dataset through the notebook.
5. Generate the forecasting models, evaluation metrics and figures.

Some statistical model searches and estimation stages may require considerable execution time.

## 12. Outputs

The notebook generates:

- Exploratory analysis and stationarity plots
- Model selection and validation results
- Test-period forecasts and accuracy comparisons
- Residual and forecast error diagnostics
- Prediction interval analysis
- Final 24-hour forecasts
- Comparative model evaluation figures

## 13. Validation and Coding Practices

The notebook includes reusable functions, explanatory Markdown, code comments and validation checks for forecast dimensions, missing values, timestamp alignment and feature availability.

## 14. Discussion and Conclusion

The accompanying assignment report discusses benchmark performance, statistical models, feature engineering, foundation models, forecast realism and practical model recommendations.

The overall analysis considers not only forecast accuracy but also interpretability, uncertainty, computational cost and ease of deployment.

## 15. References

- [UCI Household Electricity Dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/)
- [Statsmodels Documentation](https://www.statsmodels.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Amazon Chronos](https://github.com/amazon-science/chronos-forecasting)
- ## Running the Forecasting Pipeline

Clone the repository:

```bash
git clone https://github.com/tssneha31/Household-Electricity-Demand-Forecasting.git
cd Household-Electricity-Demand-Forecasting
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Execute the pipeline:

```bash
python run_pipeline.py
```

The pipeline contains the data preprocessing, model training,
forecasting and comparative evaluation stages.

Internet access is required for dataset and pretrained model
downloads. Execution time depends on available computational
resources.

The pipeline has been syntax-checked, but independent
end-to-end execution has not yet been verified.


