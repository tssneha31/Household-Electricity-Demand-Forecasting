"""Household electricity demand forecasting: sequential notebook pipeline.

Install requirements.txt first, then run: python run_pipeline.py
Optional: set HOUSEHOLD_PROJECT_DIR to a writable project directory.
Downloads UCI data and pretrained Chronos weights; model searches can take hours.
Existing checkpoints may be reused by the original modelling code.
Exported from the final notebook; syntax checked, not end-to-end execution tested.
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
from IPython.display import display


# ===== Notebook cell 1 (zero-based) =====
# Import essential libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests

from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

# Set random seed for reproducibility
np.random.seed(42)

# Configure visualisations
sns.set_theme(style="whitegrid")

print("Libraries imported successfully!")

# ===== Notebook cell 2 (zero-based) =====
import os
from pathlib import Path
import requests
from zipfile import ZipFile
from io import BytesIO

# Define a portable project directory
PROJECT_DIR = Path(
    os.environ.get(
        "HOUSEHOLD_PROJECT_DIR",
        "Household_Electricity_Project"
    )
).expanduser().resolve()

# Organise project files
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = PROJECT_DIR / "models"

for directory in [DATA_DIR, OUTPUT_DIR, FIGURE_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Official UCI dataset URL
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

DATA_FILE = DATA_DIR / "household_power_consumption.txt"


def download_dataset(url, destination):
    """Download and extract the dataset if it is not available."""

    if destination.exists() and destination.stat().st_size > 0:
        print("Dataset already exists.")
        return destination

    response = requests.get(url, timeout=180)
    response.raise_for_status()

    with ZipFile(BytesIO(response.content)) as archive:
        with archive.open(destination.name) as source:
            destination.write_bytes(source.read())

    print("Dataset downloaded successfully!")
    return destination


# Display the project structure
print("Project directory:", PROJECT_DIR)
print("Data directory:", DATA_DIR)
print("Output directory:", OUTPUT_DIR)
print("Figure directory:", FIGURE_DIR)
print("Model directory:", MODEL_DIR)

download_dataset(DATA_URL, DATA_FILE)

# ===== Notebook cell 3 (zero-based) =====
# Load and prepare the electricity consumption dataset

def load_dataset(file_path):
    """
    Load the dataset, handle missing-value markers,
    and convert date and time into a datetime index.
    """

    df = pd.read_csv(
        file_path,
        sep=";",
        na_values=["?"],
        low_memory=False
    )

    # Combine Date and Time into a single timestamp
    df["Datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S"
    )

    # Remove original date and time columns
    df = df.drop(columns=["Date", "Time"])

    # Set timestamp as index and sort chronologically
    df = df.set_index("Datetime").sort_index()

    # Convert measurements to numeric values
    df = df.apply(pd.to_numeric, errors="coerce")

    return df


# Load the dataset
df = load_dataset(DATA_FILE)

# Display basic dataset information
print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Start date:", df.index.min())
print("End date:", df.index.max())

# Display the first five observations
display(df.head())

# ===== Notebook cell 5 (zero-based) =====
# Examine dataset quality and missing observations

def assess_data_quality(df):
    """Generate a summary of dataset quality."""

    print("=" * 60)
    print("DATA QUALITY ASSESSMENT")
    print("=" * 60)

    # Dataset dimensions
    print("\nTotal observations:", len(df))
    print("Total variables:", df.shape[1])

    # Check duplicate timestamps
    print("\nDuplicate timestamps:",
          df.index.duplicated().sum())

    # Check chronological ordering
    print("Chronologically sorted:",
          df.index.is_monotonic_increasing)

    # Check data types
    print("\nDATA TYPES")
    display(df.dtypes.to_frame("Data_Type"))

    # Calculate missing values
    missing_summary = pd.DataFrame({
        "Missing_Count": df.isna().sum(),
        "Missing_Percentage": df.isna().mean() * 100,
        "Valid_Count": df.notna().sum()
    })

    print("\nMISSING VALUE SUMMARY")
    display(missing_summary.round(4))

    # Check sampling intervals
    print("\nSAMPLING INTERVALS")
    intervals = df.index.to_series().diff()
    display(intervals.value_counts().head())

    # Check missing timestamps
    expected_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="1min"
    )

    missing_timestamps = expected_index.difference(df.index)

    print("\nExpected timestamps:", len(expected_index))
    print("Missing timestamps:", len(missing_timestamps))

    # Save results for reproducibility
    missing_summary.to_csv(
        OUTPUT_DIR / "missing_value_summary.csv"
    )

    return missing_summary


missing_summary = assess_data_quality(df)

# ===== Notebook cell 8 (zero-based) =====
# Calculate descriptive statistics
descriptive_stats = df.describe().T

# Additional distribution statistics
descriptive_stats["skewness"] = df.skew()
descriptive_stats["kurtosis"] = df.kurtosis()

# Calculate interquartile range
descriptive_stats["IQR"] = (
    descriptive_stats["75%"] -
    descriptive_stats["25%"]
)

print("DESCRIPTIVE STATISTICS")
display(descriptive_stats.round(4))

# Save numerical results
descriptive_stats.to_csv(
    OUTPUT_DIR / "descriptive_statistics.csv"
)

# ===== Notebook cell 11 (zero-based) =====
# Analyse missing-value patterns

TARGET = "Global_active_power"

# Identify missing target observations
missing_mask = df[TARGET].isna()

# Check whether missing values occur simultaneously
same_missing_pattern = (
    df.isna().eq(missing_mask, axis=0)
    .all()
    .all()
)

print("Identical missing timestamps across all variables:",
      same_missing_pattern)

# Identify consecutive missing-value intervals
gap_groups = (
    missing_mask != missing_mask.shift(fill_value=False)
).cumsum()

# Calculate the length of each missing interval
missing_runs = missing_mask[missing_mask].groupby(
    gap_groups[missing_mask]
).size()

print("\nMISSING INTERVAL ANALYSIS")
print("Number of missing intervals:", len(missing_runs))
print("Average gap (minutes):", round(missing_runs.mean(), 2))
print("Median gap (minutes):", missing_runs.median())
print("Longest gap (minutes):", missing_runs.max())
print("Longest gap (hours):", round(missing_runs.max() / 60, 2))

# Display the ten longest missing intervals
print("\nTEN LONGEST MISSING INTERVALS")
display(
    missing_runs.nlargest(10).to_frame("Duration_minutes")
)

# ===== Notebook cell 13 (zero-based) =====
# Calculate monthly missing-value percentages
monthly_missing = missing_mask.resample("MS").mean() * 100

# Plot missing measurements over time
fig, ax = plt.subplots(figsize=(15, 5))

ax.bar(
    monthly_missing.index,
    monthly_missing.values,
    width=20,
    color="steelblue",
    edgecolor="black",
    linewidth=0.4
)

ax.set_title(
    "Monthly Distribution of Missing Electricity Measurements",
    fontsize=14
)

ax.set_xlabel("Month")
ax.set_ylabel("Missing observations (%)")

ax.axhline(
    y=missing_mask.mean() * 100,
    color="red",
    linestyle="--",
    label="Overall missing percentage"
)
#
ax.legend()

fig.autofmt_xdate()
fig.tight_layout()

# Save figure for the report
fig.savefig(
    FIGURE_DIR / "01_missing_value_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ===== Notebook cell 16 (zero-based) =====
# Convert minute-level measurements into hourly observations

def resample_hourly(df, min_valid_minutes=48):
    """
    Aggregate electricity measurements to hourly frequency
    and apply a minimum data coverage requirement.
    """

    aggregation = {
        "Global_active_power": "mean",
        "Global_reactive_power": "mean",
        "Voltage": "mean",
        "Global_intensity": "mean",
        "Sub_metering_1": lambda x: x.sum(min_count=1),
        "Sub_metering_2": lambda x: x.sum(min_count=1),
        "Sub_metering_3": lambda x: x.sum(min_count=1)
    }

    # Perform hourly aggregation
    hourly = df.resample("1h").agg(aggregation)

    # Count recorded and valid minutes in each hour
    hourly["recorded_minutes"] = df.resample("1h").size()

    hourly["valid_minutes"] = (
        df["Global_active_power"]
        .resample("1h")
        .count()
    )

    # Calculate hourly data coverage
    hourly["coverage_percentage"] = (
        hourly["valid_minutes"] / 60
    ) * 100

    # Mark insufficiently observed hours as missing
    hourly.loc[
        hourly["valid_minutes"] < min_valid_minutes,
        list(aggregation.keys())
    ] = np.nan

    # Exclude incomplete boundary hours
    hourly = hourly.loc[
        hourly["recorded_minutes"] == 60
    ].copy()

    return hourly.asfreq("1h")


# Apply hourly resampling
hourly = resample_hourly(df)

print("Hourly resampling completed successfully!")
print("Original dataset shape:", df.shape)
print("Hourly dataset shape:", hourly.shape)
print("Hourly start date:", hourly.index.min())
print("Hourly end date:", hourly.index.max())

# Calculate reduction in dataset size
reduction = (1 - len(hourly) / len(df)) * 100

print(f"Reduction in observations: {reduction:.2f}%")

display(hourly.head())

# ===== Notebook cell 17 (zero-based) =====
# Assess data quality after hourly aggregation

hourly_missing_summary = pd.DataFrame({
    "Missing_Count": hourly.isna().sum(),
    "Missing_Percentage": hourly.isna().mean() * 100,
    "Valid_Count": hourly.notna().sum()
})

print("HOURLY MISSING VALUE SUMMARY")
display(hourly_missing_summary.round(4))

print("\nHOURLY DATA COVERAGE")
display(hourly["coverage_percentage"].describe())

# Save results
hourly_missing_summary.to_csv(
    OUTPUT_DIR / "hourly_missing_summary.csv"
)

hourly.to_csv(
    DATA_DIR / "hourly_electricity_demand.csv"
)

# ===== Notebook cell 20 (zero-based) =====
# Visualise the complete hourly electricity demand series

fig, ax = plt.subplots(figsize=(16, 5))

ax.plot(
    hourly.index,
    hourly["Global_active_power"],
    color="steelblue",
    linewidth=0.5,
    label="Hourly electricity demand"
)

ax.set_title(
    "Hourly Household Electricity Demand (2006–2010)",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Date")
ax.set_ylabel("Global Active Power (kW)")

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

# Save high-resolution figure for the final report
fig.savefig(
    FIGURE_DIR / "02_hourly_electricity_demand.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ===== Notebook cell 22 (zero-based) =====
# Visualise seven days of hourly electricity demand

weekly_sample = hourly.loc[
    "2010-01-04":"2010-01-10",
    "Global_active_power"
]

fig, ax = plt.subplots(figsize=(15, 5))

ax.plot(
    weekly_sample.index,
    weekly_sample.values,
    color="steelblue",
    linewidth=1.5,
    label="Hourly electricity demand"
)

# Add vertical lines to distinguish individual days
for day in pd.date_range(
    "2010-01-04",
    "2010-01-10",
    freq="D"
):
    ax.axvline(
        day,
        color="gray",
        linestyle="--",
        alpha=0.4
    )

ax.set_title(
    "Weekly Household Electricity Demand (4–10 January 2010)",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Date and Time")
ax.set_ylabel("Global Active Power (kW)")
ax.legend()
ax.grid(alpha=0.3)

fig.autofmt_xdate()
fig.tight_layout()

# Save figure for the final report
fig.savefig(
    FIGURE_DIR / "03_weekly_electricity_demand.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ===== Notebook cell 25 (zero-based) =====
# Analyse average daily demand using training data only

# Reserve the final 14 complete days for testing
TEST_HOURS = 14 * 24

eda_test_end = hourly.index.max().normalize() - pd.Timedelta(hours=1)
eda_test_start = eda_test_end - pd.Timedelta(hours=TEST_HOURS - 1)

# Exclude the test period and subsequent observations
eda_data = hourly.loc[hourly.index < eda_test_start].copy()

assert len(eda_data) == 34230
assert eda_data.index.max() < eda_test_start

# Extract calendar-based features
eda_data["Hour"] = eda_data.index.hour
eda_data["Day_of_Week"] = eda_data.index.dayofweek

eda_data["Day_Type"] = np.where(
    eda_data["Day_of_Week"] < 5,
    "Weekday",
    "Weekend"
)

# Calculate average hourly demand by day type
daily_profile = eda_data.groupby(
    ["Hour", "Day_Type"]
)["Global_active_power"].mean().unstack()

print("TRAINING-ONLY EDA")
print("Observations:", len(eda_data))
print("Start:", eda_data.index.min())
print("End:", eda_data.index.max())
print("Test overlap: 0 hours")

print("\nAVERAGE HOURLY ELECTRICITY DEMAND (kW)")
display(daily_profile.round(4))

# Compare weekday and weekend consumption
fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(
    daily_profile.index,
    daily_profile["Weekday"],
    marker="o",
    color="steelblue",
    linewidth=2,
    label="Weekday"
)

ax.plot(
    daily_profile.index,
    daily_profile["Weekend"],
    marker="s",
    color="darkorange",
    linewidth=2,
    label="Weekend"
)

ax.set_title(
    "Average Daily Electricity Demand: Weekday vs Weekend",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Hour of the Day")
ax.set_ylabel("Average Global Active Power (kW)")
ax.set_xticks(range(24))
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

# Save the corrected figure and results
fig.savefig(
    FIGURE_DIR / "04_daily_consumption_profiles.png",
    dpi=300,
    bbox_inches="tight"
)

daily_profile.to_csv(
    OUTPUT_DIR / "daily_consumption_profiles.csv"
)

plt.show()

# ===== Notebook cell 28 (zero-based) =====
# Seasonal-Trend decomposition using LOESS

from statsmodels.tsa.seasonal import STL

# Use historical training data only
historical_target = eda_data["Global_active_power"]

# Identify uninterrupted segments of valid observations
valid_mask = historical_target.notna()

segment_ids = (
    valid_mask != valid_mask.shift(fill_value=False)
).cumsum()

# Select the longest uninterrupted valid segment
valid_segments = historical_target[valid_mask].groupby(
    segment_ids[valid_mask]
)

segment_lengths = valid_segments.size()

longest_segment_id = segment_lengths.idxmax()

stl_series = valid_segments.get_group(
    longest_segment_id
).asfreq("1h")

print("STL DECOMPOSITION DATA")
print("Start date:", stl_series.index.min())
print("End date:", stl_series.index.max())
print("Number of observations:", len(stl_series))
print("Missing values:", stl_series.isna().sum())
print("Seasonal period: 24 hours")

# Perform robust STL decomposition
stl_result = STL(
    stl_series,
    period=24,
    robust=True
).fit()

# Calculate seasonal and trend strength
residual_variance = stl_result.resid.var()

seasonal_strength = max(
    0,
    1 - residual_variance /
    (stl_result.seasonal + stl_result.resid).var()
)

trend_strength = max(
    0,
    1 - residual_variance /
    (stl_result.trend + stl_result.resid).var()
)

print(f"\nSeasonal strength: {seasonal_strength:.4f}")
print(f"Trend strength: {trend_strength:.4f}")

# Plot decomposition components
fig = stl_result.plot()
fig.set_size_inches(15, 10)

fig.suptitle(
    "STL Decomposition of Hourly Electricity Demand",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.96])

# Save figure for the final report
fig.savefig(
    FIGURE_DIR / "05_stl_decomposition.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ===== Notebook cell 31 (zero-based) =====
# Perform the Augmented Dickey-Fuller test

from statsmodels.tsa.stattools import adfuller


def perform_adf_test(series, series_name):
    """Perform and summarise the ADF unit root test."""

    if series.isna().any():
        raise ValueError("ADF input contains missing values.")

    result = adfuller(
        series,
        regression="c",
        autolag="AIC"
    )

    print("AUGMENTED DICKEY-FULLER TEST")
    print("=" * 50)

    print("Series:", series_name)
    print("ADF statistic:", round(result[0], 6))
    print("P-value:", f"{result[1]:.6e}")
    print("Number of lags:", result[2])
    print("Observations used:", result[3])

    print("\nCRITICAL VALUES")

    for level, value in result[4].items():
        print(f"{level}: {value:.6f}")

    print("\nCONCLUSION")

    if result[1] <= 0.05:
        print("Reject the null hypothesis.")
        print("Evidence against a unit root.")
    else:
        print("Fail to reject the null hypothesis.")
        print("Insufficient evidence against a unit root.")

    return result


adf_original = perform_adf_test(
    stl_series,
    "Original Hourly Electricity Demand"
)

# ===== Notebook cell 34 (zero-based) =====
# Perform the KPSS stationarity test

from statsmodels.tsa.stattools import kpss


def perform_kpss_test(series, series_name):
    """Perform and summarise the KPSS stationarity test."""

    # Check for missing observations
    if series.isna().any():
        raise ValueError("KPSS input contains missing values.")

    # Perform KPSS test for level stationarity
    result = kpss(
        series,
        regression="c",
        nlags="auto"
    )

    print("=" * 60)
    print("KPSS STATIONARITY TEST")
    print("=" * 60)

    print("Series:", series_name)
    print("KPSS statistic:", round(result[0], 6))
    print("P-value:", result[1])
    print("Number of lags:", result[2])

    print("\nCRITICAL VALUES")

    for level, value in result[3].items():
        print(f"{level}: {value:.6f}")

    print("\nCONCLUSION")

    if result[1] <= 0.05:
        print("Reject the null hypothesis.")
        print("Evidence against level stationarity.")
    else:
        print("Fail to reject the null hypothesis.")
        print("Insufficient evidence against level stationarity.")

    return result


# Test the original hourly electricity demand series
kpss_original = perform_kpss_test(
    stl_series,
    "Original Hourly Electricity Demand"
)

# ===== Notebook cell 37 (zero-based) =====
# Autocorrelation analysis of hourly electricity demand

from statsmodels.tsa.stattools import acf
from statsmodels.graphics.tsaplots import plot_acf

# Maximum lag: two weeks of hourly observations
MAX_ACF_LAG = 336

# Calculate autocorrelation coefficients
acf_values = acf(
    stl_series,
    nlags=MAX_ACF_LAG,
    fft=True
)

# Select important hourly and seasonal lags
selected_lags = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336]

# Create a summary table
acf_summary = pd.DataFrame({
    "Lag_hours": selected_lags,
    "Autocorrelation": [
        acf_values[lag] for lag in selected_lags
    ]
})

print("=" * 60)
print("AUTOCORRELATION ANALYSIS")
print("=" * 60)

display(acf_summary.round(4))

# Create short-term and extended ACF plots
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

# Short-term autocorrelation
plot_acf(
    stl_series,
    lags=72,
    zero=False,
    alpha=0.05,
    fft=True,
    ax=axes[0]
)

axes[0].set_title(
    "Short-Term Autocorrelation (72 Hours)",
    fontweight="bold"
)

axes[0].set_xlabel("Lag (Hours)")
axes[0].set_ylabel("Autocorrelation")

# Highlight daily seasonal lags
for lag in [24, 48, 72]:
    axes[0].axvline(
        lag,
        color="darkorange",
        linestyle="--",
        alpha=0.7
    )

# Extended autocorrelation
plot_acf(
    stl_series,
    lags=MAX_ACF_LAG,
    zero=False,
    alpha=0.05,
    fft=True,
    ax=axes[1]
)

axes[1].set_title(
    "Extended Autocorrelation (336 Hours)",
    fontweight="bold"
)

axes[1].set_xlabel("Lag (Hours)")
axes[1].set_ylabel("Autocorrelation")

# Highlight weekly seasonal lags
for lag in [168, 336]:
    axes[1].axvline(
        lag,
        color="red",
        linestyle="--",
        alpha=0.7
    )

for ax in axes:
    ax.grid(alpha=0.3)

fig.tight_layout()

# Save figure for the final report
fig.savefig(
    FIGURE_DIR / "06_autocorrelation_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

# Save numerical results
acf_summary.to_csv(
    OUTPUT_DIR / "acf_summary.csv",
    index=False
)

plt.show()

# ===== Notebook cell 40 (zero-based) =====
# Partial autocorrelation analysis of hourly demand

from statsmodels.tsa.stattools import pacf
from statsmodels.graphics.tsaplots import plot_pacf

# Examine up to one week of hourly lags
MAX_PACF_LAG = 168

# Calculate partial autocorrelation coefficients
pacf_values = pacf(
    stl_series,
    nlags=MAX_PACF_LAG,
    method="ywm"
)

# Select important short-term and seasonal lags
pacf_selected_lags = [
    1, 2, 3, 4, 5, 6, 12, 24, 48, 72, 168
]

# Create numerical summary
pacf_summary = pd.DataFrame({
    "Lag_hours": pacf_selected_lags,
    "Partial_Autocorrelation": [
        pacf_values[lag]
        for lag in pacf_selected_lags
    ]
})

print("=" * 60)
print("PARTIAL AUTOCORRELATION ANALYSIS")
print("=" * 60)

print(pacf_summary.round(4).to_string(index=False))

# Create short-term and extended PACF plots
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

# Short-term PACF
plot_pacf(
    stl_series,
    lags=48,
    method="ywm",
    zero=False,
    alpha=0.05,
    ax=axes[0]
)

axes[0].set_title(
    "Short-Term Partial Autocorrelation (48 Hours)",
    fontweight="bold"
)

# Highlight daily seasonal lags
for lag in [24, 48]:
    axes[0].axvline(
        lag,
        color="darkorange",
        linestyle="--",
        alpha=0.7
    )

# Extended PACF
plot_pacf(
    stl_series,
    lags=MAX_PACF_LAG,
    method="ywm",
    zero=False,
    alpha=0.05,
    ax=axes[1]
)

axes[1].set_title(
    "Extended Partial Autocorrelation (168 Hours)",
    fontweight="bold"
)

# Highlight weekly seasonal lag
axes[1].axvline(
    168,
    color="red",
    linestyle="--",
    alpha=0.7
)

# Format both plots
for ax in axes:
    ax.set_xlabel("Lag (Hours)")
    ax.set_ylabel("Partial Autocorrelation")
    ax.grid(alpha=0.3)

fig.tight_layout()

# Save high-resolution figure
fig.savefig(
    FIGURE_DIR / "07_partial_autocorrelation.png",
    dpi=300,
    bbox_inches="tight"
)

# Save numerical results
pacf_summary.to_csv(
    OUTPUT_DIR / "pacf_summary.csv",
    index=False
)

plt.show()

# ===== Notebook cell 43 (zero-based) =====
# Ordinary differencing and stationarity analysis

from statsmodels.tsa.stattools import adfuller, kpss, acf

# Create original and differenced series
differenced_series = {
    0: stl_series.copy(),
    1: stl_series.diff().dropna(),
    2: stl_series.diff().diff().dropna()
}

# Reusable stationarity evaluation function
def evaluate_stationarity(series, order):
    """Evaluate stationarity after differencing."""

    series = series.dropna()

    adf_result = adfuller(
        series,
        regression="c",
        autolag="AIC"
    )

    kpss_result = kpss(
        series,
        regression="c",
        nlags="auto"
    )

    return {
        "Differencing_order": order,
        "Observations": len(series),
        "Mean": series.mean(),
        "Std": series.std(),
        "ADF_statistic": adf_result[0],
        "ADF_p_value": adf_result[1],
        "KPSS_statistic": kpss_result[0],
        "KPSS_p_value": kpss_result[1],
        "Lag1_ACF": acf(
            series, nlags=1, fft=True
        )[1]
    }

# Evaluate all three differencing orders
differencing_summary = pd.DataFrame([
    evaluate_stationarity(series, order)
    for order, series in differenced_series.items()
])

print("=" * 70)
print("ORDINARY DIFFERENCING AND STATIONARITY COMPARISON")
print("=" * 70)

print(
    differencing_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6g}"
    )
)

# Plot original and differenced series
fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 11),
    sharex=True
)

titles = {
    0: "Original Hourly Electricity Demand (d = 0)",
    1: "First-Order Differencing (d = 1)",
    2: "Second-Order Differencing (d = 2)"
}

colors = ["steelblue", "darkorange", "seagreen"]

for order, series in differenced_series.items():

    # Display the final seven days of the segment
    plot_series = series.iloc[-168:]

    axes[order].plot(
        plot_series.index,
        plot_series.values,
        color=colors[order],
        linewidth=1.2
    )

    axes[order].set_title(
        titles[order],
        fontweight="bold"
    )

    axes[order].set_ylabel("Power (kW)")
    axes[order].grid(alpha=0.3)

    if order > 0:
        axes[order].axhline(
            0,
            color="black",
            linestyle="--",
            alpha=0.5
        )

axes[-1].set_xlabel("Date and Time")

fig.suptitle(
    "Comparison of Ordinary Differencing Orders",
    fontsize=16,
    fontweight="bold"
)

fig.autofmt_xdate()
fig.tight_layout()

# Save figure for final report
fig.savefig(
    FIGURE_DIR / "08_ordinary_differencing.png",
    dpi=300,
    bbox_inches="tight"
)

# Save numerical results
differencing_summary.to_csv(
    OUTPUT_DIR / "ordinary_differencing_summary.csv",
    index=False
)

plt.show()

# ===== Notebook cell 46 (zero-based) =====
# Seasonal differencing and stationarity analysis

SEASONAL_PERIOD = 24

# Define four candidate transformations
seasonal_series = {
    (0, 0): stl_series.copy(),
    (1, 0): stl_series.diff().dropna(),
    (0, 1): stl_series.diff(
        SEASONAL_PERIOD
    ).dropna(),
    (1, 1): stl_series.diff().diff(
        SEASONAL_PERIOD
    ).dropna()
}

# Evaluate each transformation
seasonal_results = []

for (d, D), series in seasonal_series.items():

    # Reuse the previous stationarity function
    result = evaluate_stationarity(series, d)

    # Calculate daily and weekly autocorrelation
    acf_values = acf(
        series,
        nlags=168,
        fft=True
    )

    result["d"] = d
    result["D"] = D
    result["Lag24_ACF"] = acf_values[24]
    result["Lag168_ACF"] = acf_values[168]

    seasonal_results.append(result)

# Construct comparison table
seasonal_summary = pd.DataFrame(seasonal_results)

selected_columns = [
    "d",
    "D",
    "Observations",
    "Mean",
    "Std",
    "ADF_statistic",
    "ADF_p_value",
    "KPSS_statistic",
    "KPSS_p_value",
    "Lag1_ACF",
    "Lag24_ACF",
    "Lag168_ACF"
]

seasonal_summary = seasonal_summary[selected_columns]

print("=" * 75)
print("SEASONAL DIFFERENCING AND STATIONARITY COMPARISON")
print("=" * 75)

print(
    seasonal_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6g}"
    )
)

# Plot the four transformations
fig, axes = plt.subplots(
    4, 1,
    figsize=(15, 13),
    sharex=True
)

titles = [
    "Original Series (d=0, D=0)",
    "Ordinary Differencing (d=1, D=0)",
    "Seasonal Differencing (d=0, D=1)",
    "Combined Differencing (d=1, D=1)"
]

colors = [
    "steelblue",
    "darkorange",
    "seagreen",
    "purple"
]

for i, ((d, D), series) in enumerate(
    seasonal_series.items()
):

    # Display the final seven days
    plot_series = series.iloc[-168:]

    axes[i].plot(
        plot_series.index,
        plot_series.values,
        color=colors[i],
        linewidth=1.2
    )

    axes[i].set_title(
        titles[i],
        fontweight="bold"
    )

    axes[i].set_ylabel("Power (kW)")
    axes[i].grid(alpha=0.3)

    if d > 0 or D > 0:
        axes[i].axhline(
            0,
            color="black",
            linestyle="--",
            alpha=0.5
        )

axes[-1].set_xlabel("Date and Time")

fig.suptitle(
    "Comparison of Seasonal Differencing Methods",
    fontsize=16,
    fontweight="bold"
)

fig.autofmt_xdate()
fig.tight_layout()

# Save figure for final report
fig.savefig(
    FIGURE_DIR / "09_seasonal_differencing.png",
    dpi=300,
    bbox_inches="tight"
)

# Save numerical results
seasonal_summary.to_csv(
    OUTPUT_DIR / "seasonal_differencing_summary.csv",
    index=False
)

plt.show()

# ===== Notebook cell 51 (zero-based) =====
# Inspect available time-series DataFrames

import pandas as pd

print("=" * 65)
print("AVAILABLE TIME-SERIES DATAFRAMES")
print("=" * 65)

for name, obj in list(globals().items()):

    if isinstance(obj, pd.DataFrame) and not name.startswith("_"):

        if isinstance(obj.index, pd.DatetimeIndex):

            print(f"\nDataFrame name: {name}")
            print(f"Shape: {obj.shape}")
            print(f"Start date: {obj.index.min()}")
            print(f"End date: {obj.index.max()}")
            print(f"Index frequency: {obj.index.freq}")

            if "Global_active_power" in obj.columns:
                print(
                    "Missing target values:",
                    obj["Global_active_power"].isna().sum()
                )

            print("-" * 65)

# ===== Notebook cell 53 (zero-based) =====
# Create the hourly forecasting series

target = hourly["Global_active_power"].copy()
target = target.sort_index().asfreq("h")

# Identify the final complete calendar day
test_end = target.index.max().normalize() - pd.Timedelta(hours=1)

# Reserve 14 complete days for testing
test_start = test_end - pd.Timedelta(hours=335)

# Chronological split
train = target.loc[target.index < test_start].copy()
test = target.loc[test_start:test_end].copy()

# Display split information
print("=" * 60)
print("CHRONOLOGICAL TRAIN/TEST SPLIT")
print("=" * 60)

print("\nTRAINING SET")
print("Start:", train.index.min())
print("End:", train.index.max())
print("Observations:", len(train))
print("Missing values:", train.isna().sum())

print("\nTEST SET")
print("Start:", test.index.min())
print("End:", test.index.max())
print("Observations:", len(test))
print("Missing values:", test.isna().sum())

print("\nVALIDATION CHECKS")
print("No overlap:", train.index.max() < test.index.min())
print("Correct test length:", len(test) == 336)
print("Training frequency:", train.index.freq)
print("Testing frequency:", test.index.freq)

# ===== Notebook cell 56 (zero-based) =====
# Causal missing-value imputation

import numpy as np

def impute_historical(series):
    """Fill missing values using available past observations."""

    filled = series.copy()

    methods = {
        "Weekly seasonal": 0,
        "Daily seasonal": 0,
        "Forward fill": 0
    }

    for i in range(len(filled)):

        if pd.isna(filled.iloc[i]):

            # Prefer the same hour from the previous week
            if i >= 168 and pd.notna(filled.iloc[i - 168]):
                filled.iloc[i] = filled.iloc[i - 168]
                methods["Weekly seasonal"] += 1

            # Otherwise use the same hour from the previous day
            elif i >= 24 and pd.notna(filled.iloc[i - 24]):
                filled.iloc[i] = filled.iloc[i - 24]
                methods["Daily seasonal"] += 1

            # Fallback to the previous available hour
            elif i > 0 and pd.notna(filled.iloc[i - 1]):
                filled.iloc[i] = filled.iloc[i - 1]
                methods["Forward fill"] += 1

    return filled, methods


# Preserve the original training observations
train_original = train.copy()

# Apply imputation to training data only
train_clean, imputation_methods = impute_historical(
    train_original
)

# Report missing-value treatment
print("=" * 60)
print("TRAINING DATA MISSING VALUE TREATMENT")
print("=" * 60)

print("Training observations:", len(train_clean))
print("Missing before:", train_original.isna().sum())
print("Missing after:", train_clean.isna().sum())

print("\nIMPUTATION METHODS")

for method, count in imputation_methods.items():
    print(f"{method}: {count}")

print("\nVALIDATION CHECKS")

observed_mask = train_original.notna()

print(
    "Original observed values preserved:",
    train_clean[observed_mask].equals(
        train_original[observed_mask]
    )
)

print(
    "Hourly frequency preserved:",
    train_clean.index.freq
)

print("Missing test values:", test.isna().sum())

print(
    "Percentage of training values imputed:",
    round(train_original.isna().mean() * 100, 4)
)

# Compare descriptive statistics
imputation_summary = pd.DataFrame({
    "Before_imputation": train_original.describe(),
    "After_imputation": train_clean.describe()
})

print("\nDESCRIPTIVE STATISTICS COMPARISON")
print(imputation_summary.round(4).to_string())

# Save imputation summary
imputation_summary.to_csv(
    OUTPUT_DIR / "imputation_summary.csv"
)

# ===== Notebook cell 59 (zero-based) =====
# Define common forecasting evaluation metrics

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_forecast(actual, predicted):
    """Calculate MAE, RMSE, MAPE and sMAPE for aligned forecasts."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    # Validate forecast inputs
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted lengths differ.")

    if actual.size == 0:
        raise ValueError("Inputs cannot be empty.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Inputs contain missing or infinite values.")

    # Calculate absolute and squared error metrics
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    absolute_errors = np.abs(actual - predicted)

    # Exclude zero actual values from MAPE
    nonzero = actual != 0

    mape = (
        100 * np.mean(
            absolute_errors[nonzero] / np.abs(actual[nonzero])
        )
        if nonzero.any() else np.nan
    )

    # Calculate sMAPE safely when both values are zero
    denominator = np.abs(actual) + np.abs(predicted)

    smape = 200 * np.mean(
        np.divide(
            absolute_errors,
            denominator,
            out=np.zeros_like(actual),
            where=denominator != 0
        )
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "sMAPE (%)": smape
    }


# Validate the function using synthetic forecasts
actual_example = [1.0, 2.0, 3.0, 4.0]
predicted_example = [1.1, 1.8, 3.2, 3.9]

print("=" * 60)
print("EVALUATION FUNCTION VALIDATION")
print("=" * 60)

example_results = evaluate_forecast(
    actual_example,
    predicted_example
)

for metric, value in example_results.items():
    print(f"{metric}: {value:.4f}")


# Check perfect predictions
perfect_results = evaluate_forecast(
    actual_example,
    actual_example
)

print("\nPERFECT FORECAST CHECK")

for metric, value in perfect_results.items():
    print(f"{metric}: {value:.4f}")

assert all(
    value == 0 for value in perfect_results.values()
)


# Check percentage metrics when actual values include zero
zero_results = evaluate_forecast(
    [0.0, 1.0],
    [0.0, 2.0]
)

assert np.isclose(zero_results["MAPE (%)"], 100.0)
assert np.isclose(zero_results["sMAPE (%)"], 100 / 3)

all_zero_results = evaluate_forecast(
    [0.0, 0.0],
    [0.0, 0.0]
)

assert np.isnan(all_zero_results["MAPE (%)"])
assert all_zero_results["sMAPE (%)"] == 0

print("\nZero-value handling: Passed")
print("All validation checks passed: True")
print("Evaluation function available:", callable(evaluate_forecast))

# ===== Notebook cell 61 (zero-based) =====
# Naïve benchmark: rolling 24-hour forecasts

FORECAST_HORIZON = 24

naive_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="Naive"
)

# Generate forecasts at each daily origin
for start in range(0, len(test), FORECAST_HORIZON):

    # Use only observations available before the forecast
    history = pd.concat([train_clean, test.iloc[:start]])

    # Last observed electricity demand
    last_value = history.iloc[-1]

    # Predict the next 24 hours
    naive_forecast.iloc[
        start:start + FORECAST_HORIZON
    ] = last_value

# Evaluate forecast accuracy
naive_metrics = evaluate_forecast(test, naive_forecast)

print("=" * 60)
print("NAIVE BENCHMARK RESULTS")
print("=" * 60)

for metric, value in naive_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nVALIDATION CHECKS")
print("Forecast observations:", len(naive_forecast))
print("Missing predictions:", naive_forecast.isna().sum())
print("Index alignment:", naive_forecast.index.equals(test.index))
print("Forecast origins:", len(test) // FORECAST_HORIZON)

# Store forecasts and model performance
forecast_results = pd.DataFrame({"Actual": test})
forecast_results["Naive"] = naive_forecast

model_results = pd.DataFrame(
    [naive_metrics],
    index=["Naive"]
)

# Plot actual versus predicted demand
plt.figure(figsize=(15, 5))

plt.plot(test, label="Actual", linewidth=1.2)
plt.plot(
    naive_forecast,
    label="Naive Forecast",
    linestyle="--",
    linewidth=1.2
)

plt.title("Naive Forecast vs Actual Electricity Demand")
plt.xlabel("Date")
plt.ylabel("Active Power (kW)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "naive_forecast.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ===== Notebook cell 64 (zero-based) =====
# Seasonal naive benchmark (daily seasonality)

SEASONAL_PERIOD = 24

seasonal_naive_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="Seasonal_Naive"
)

# Generate rolling 24-hour forecasts
for start in range(0, len(test), FORECAST_HORIZON):

    # Use only observations available at the forecast origin
    history = pd.concat([train_clean, test.iloc[:start]])

    # Repeat the previous day's hourly consumption
    predictions = history.iloc[-SEASONAL_PERIOD:].to_numpy()

    seasonal_naive_forecast.iloc[
        start:start + FORECAST_HORIZON
    ] = predictions

# Evaluate forecast accuracy
seasonal_naive_metrics = evaluate_forecast(
    test,
    seasonal_naive_forecast
)

print("=" * 60)
print("SEASONAL NAIVE BENCHMARK RESULTS")
print("=" * 60)

for metric, value in seasonal_naive_metrics.items():
    print(f"{metric}: {value:.4f}")

# Validation checks
print("\nVALIDATION CHECKS")
print("Forecast observations:", len(seasonal_naive_forecast))
print("Missing predictions:", seasonal_naive_forecast.isna().sum())
print("Index alignment:", seasonal_naive_forecast.index.equals(test.index))
print("Forecast origins:", len(test) // FORECAST_HORIZON)

# Store forecasts and evaluation results
forecast_results["Seasonal_Naive"] = seasonal_naive_forecast

model_results.loc["Seasonal_Naive"] = seasonal_naive_metrics

# Compare benchmark performance
print("\nBENCHMARK COMPARISON")
print(model_results.round(4).to_string())

# Plot actual and predicted demand
plt.figure(figsize=(15, 5))

plt.plot(test, label="Actual", linewidth=1.2)

plt.plot(
    seasonal_naive_forecast,
    label="Seasonal Naive Forecast",
    linestyle="--",
    linewidth=1.2
)

plt.title("Seasonal Naive Forecast vs Actual Electricity Demand")
plt.xlabel("Date")
plt.ylabel("Active Power (kW)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "seasonal_naive_forecast.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ===== Notebook cell 67 (zero-based) =====
# Weekly seasonal naive benchmark

WEEKLY_PERIOD = 168

weekly_naive_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="Weekly_Naive"
)

# Generate rolling 24-hour forecasts
for start in range(0, len(test), FORECAST_HORIZON):

    history = pd.concat([train_clean, test.iloc[:start]])

    # Corresponding 24 hours from the previous week
    predictions = history.iloc[
        -WEEKLY_PERIOD:
        -WEEKLY_PERIOD + FORECAST_HORIZON
    ].to_numpy()

    weekly_naive_forecast.iloc[
        start:start + FORECAST_HORIZON
    ] = predictions

# Evaluate forecast accuracy
weekly_naive_metrics = evaluate_forecast(
    test,
    weekly_naive_forecast
)

print("=" * 60)
print("WEEKLY SEASONAL NAIVE RESULTS")
print("=" * 60)

for metric, value in weekly_naive_metrics.items():
    print(f"{metric}: {value:.4f}")

# Validation checks
print("\nVALIDATION CHECKS")
print("Forecast observations:", len(weekly_naive_forecast))
print("Missing predictions:", weekly_naive_forecast.isna().sum())
print("Index alignment:", weekly_naive_forecast.index.equals(test.index))
print("Forecast origins:", len(test) // FORECAST_HORIZON)

# Store forecasts and results
forecast_results["Weekly_Naive"] = weekly_naive_forecast
model_results.loc["Weekly_Naive"] = weekly_naive_metrics

print("\nBENCHMARK COMPARISON")
print(model_results.round(4).to_string())

# Plot actual versus predicted demand
plt.figure(figsize=(15, 5))

plt.plot(test, label="Actual", linewidth=1.2)

plt.plot(
    weekly_naive_forecast,
    label="Weekly Seasonal Naive",
    linestyle="--",
    linewidth=1.2
)

plt.title("Weekly Seasonal Naive Forecast vs Actual Demand")
plt.xlabel("Date")
plt.ylabel("Active Power (kW)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "weekly_naive_forecast.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ===== Notebook cell 70 (zero-based) =====
# Consolidate benchmark results

benchmark_results = model_results.loc[
    ["Naive", "Seasonal_Naive", "Weekly_Naive"]
].copy()

# Calculate improvement relative to ordinary naive
benchmark_improvement = (
    (benchmark_results.loc["Naive"] - benchmark_results)
    / benchmark_results.loc["Naive"]
) * 100

print("=" * 60)
print("FINAL BENCHMARK COMPARISON")
print("=" * 60)

print(benchmark_results.round(4).to_string())

print("\nPERCENTAGE IMPROVEMENT OVER NAIVE")
print(benchmark_improvement.round(2).to_string())

print("\nBEST MODEL BY METRIC")

for metric in benchmark_results.columns:
    best_model = benchmark_results[metric].idxmin()
    best_value = benchmark_results[metric].min()

    print(f"{metric}: {best_model} ({best_value:.4f})")

# Visual comparison of benchmark metrics
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, metric in zip(axes.flatten(), benchmark_results.columns):

    bars = ax.bar(
        ["Naive", "Daily Seasonal", "Weekly Seasonal"],
        benchmark_results[metric],
        color=["steelblue", "darkorange", "seagreen"]
    )

    ax.set_title(metric)
    ax.set_ylabel(metric)
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_ylim(0, benchmark_results[metric].max() * 1.2)
    ax.grid(axis="y", alpha=0.3)

fig.suptitle(
    "Benchmark Forecasting Model Comparison",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "benchmark_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save results for the final report
benchmark_results.to_csv(
    OUTPUT_DIR / "benchmark_results.csv"
)

benchmark_improvement.to_csv(
    OUTPUT_DIR / "benchmark_improvement.csv"
)

forecast_results.to_csv(
    OUTPUT_DIR / "benchmark_forecasts.csv"
)

print("\nBenchmark results and forecasts saved successfully.")

# ===== Notebook cell 73 (zero-based) =====
# Configure SARIMA parameter search

from itertools import product
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Non-seasonal parameter ranges
p_values = [0, 1, 2]
d_values = [0, 1, 2]
q_values = [0, 1, 2]

# Seasonal parameter ranges
P_values = [0, 1]
D_values = [0, 1]
Q_values = [0, 1]

s = 24

# Generate candidate parameter combinations
pdq = list(product(p_values, d_values, q_values))

seasonal_pdq = [
    (P, D, Q, s)
    for P, D, Q in product(P_values, D_values, Q_values)
]

sarima_candidates = list(product(pdq, seasonal_pdq))

# Reserve a training-only validation period
VALIDATION_DAYS = 14
VALIDATION_HOURS = VALIDATION_DAYS * 24

sarima_train = train_clean.iloc[:-VALIDATION_HOURS].copy()
sarima_validation = train_clean.iloc[-VALIDATION_HOURS:].copy()

# Display configuration
print("=" * 60)
print("SARIMA PARAMETER SEARCH CONFIGURATION")
print("=" * 60)

print("Non-seasonal combinations:", len(pdq))
print("Seasonal combinations:", len(seasonal_pdq))
print("Total candidate models:", len(sarima_candidates))
print("Seasonal period:", s)

print("\nDIFFERENCING ORDERS")
print("Ordinary differencing:", d_values)
print("Seasonal differencing:", D_values)

print("\nMODEL DEVELOPMENT DATA")
print("Training observations:", len(sarima_train))
print("Training start:", sarima_train.index.min())
print("Training end:", sarima_train.index.max())

print("\nVALIDATION DATA")
print("Validation observations:", len(sarima_validation))
print("Validation start:", sarima_validation.index.min())
print("Validation end:", sarima_validation.index.max())

print("\nVALIDATION CHECKS")
print("Missing training values:", sarima_train.isna().sum())
print("Missing validation values:", sarima_validation.isna().sum())

print(
    "Imputed validation observations:",
    train_original.reindex(sarima_validation.index).isna().sum()
)

print(
    "Training/validation separation:",
    sarima_train.index.max() < sarima_validation.index.min()
)

print(
    "Test set remains separate:",
    sarima_validation.index.max() < test.index.min()
)

print("\nSARIMA configuration completed.")

# ===== Notebook cell 75 (zero-based) =====
# Stage 1: Non-seasonal ARIMA parameter screening

import warnings
import time

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Use the most recent 90 days of model training data
SEARCH_DAYS = 90
SEARCH_HOURS = SEARCH_DAYS * 24

search_train = sarima_train.iloc[-SEARCH_HOURS:].copy()

arima_search_results = []

start_time = time.time()

print("=" * 65)
print("STAGE 1: ARIMA PARAMETER SEARCH")
print("=" * 65)

print("Search observations:", len(search_train))
print("Search start:", search_train.index.min())
print("Search end:", search_train.index.max())
print("Candidate models:", len(pdq))
print()

# Fit all 27 non-seasonal configurations
for i, order in enumerate(pdq, start=1):

    try:
        with warnings.catch_warnings():

            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)

            model = ARIMA(
                search_train,
                order=order,
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True
            )

            fitted = model.fit(
                method_kwargs={"maxiter": 100}
            )

        converged = fitted.mle_retvals.get(
            "converged", False
        )

        arima_search_results.append({
            "Order": order,
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "AIC": fitted.aic,
            "BIC": fitted.bic,
            "Converged": converged,
            "Error": None
        })

        print(
            f"[{i:02d}/{len(pdq)}] "
            f"ARIMA{order} | "
            f"AIC: {fitted.aic:.2f} | "
            f"Converged: {converged}"
        )

    except Exception as e:

        arima_search_results.append({
            "Order": order,
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "AIC": np.nan,
            "BIC": np.nan,
            "Converged": False,
            "Error": str(e)
        })

        print(f"[{i:02d}/{len(pdq)}] ARIMA{order} failed: {e}")

# Convert results into a DataFrame
arima_search_df = pd.DataFrame(arima_search_results)

# Retain successfully converged models
valid_arima = arima_search_df[
    arima_search_df["Converged"]
    & np.isfinite(arima_search_df["AIC"])
].copy()

valid_arima = valid_arima.sort_values("AIC")

print("\n" + "=" * 65)
print("PARAMETER SEARCH SUMMARY")
print("=" * 65)

print("Models attempted:", len(arima_search_df))
print("Converged models:", len(valid_arima))
print("Non-converged or failed:",
      len(arima_search_df) - len(valid_arima))

print("\nTOP 10 MODELS BY AIC")
print(valid_arima.head(10).round(4).to_string(index=False))

# Compare differencing orders separately
print("\nBEST MODEL FOR EACH DIFFERENCING ORDER")

best_by_d = (
    valid_arima.sort_values("AIC")
    .groupby("d")
    .head(1)
    .sort_values("d")
)

print(best_by_d.round(4).to_string(index=False))

print(
    "\nExecution time (seconds):",
    round(time.time() - start_time, 2)
)

# Save parameter search results
arima_search_df.to_csv(
    OUTPUT_DIR / "arima_parameter_search.csv",
    index=False
)

# ===== Notebook cell 77 (zero-based) =====
# Investigate the suspicious ARIMA(2,2,2) result

diagnostic_orders = [
    (2, 2, 2),
    (2, 1, 1),
    (2, 0, 2),
    (2, 2, 1)
]

diagnostic_results = []

print("=" * 65)
print("ARIMA NUMERICAL STABILITY CHECK")
print("=" * 65)

for order in diagnostic_orders:

    fitted = ARIMA(
        search_train,
        order=order,
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True
    ).fit(method_kwargs={"maxiter": 100})

    # Exclude initialisation period from residual checks
    burn = max(fitted.loglikelihood_burn, 24)
    residuals = fitted.resid.iloc[burn:]

    # Generate a 24-hour forecast
    predictions = fitted.forecast(steps=24)

    diagnostic_results.append({
        "Order": order,
        "AIC": fitted.aic,
        "Log_Likelihood": fitted.llf,
        "Sigma2": fitted.params.get("sigma2", np.nan),
        "Residual_STD": residuals.std(),
        "Converged": fitted.mle_retvals.get("converged", False),
        "Finite_Forecast": np.isfinite(predictions).all()
    })

    print(f"\nARIMA{order}")
    print("-" * 50)

    print("Estimated parameters:")
    print(fitted.params.round(8).to_string())

    print("\nLog-likelihood:", fitted.llf)
    print("AIC:", fitted.aic)
    print("Residual standard deviation:", residuals.std())

    print("Minimum forecast:", predictions.min())
    print("Maximum forecast:", predictions.max())

    print("First five forecasts:")
    print(predictions.head().round(4).to_string())

# Consolidate diagnostic results
arima_diagnostics = pd.DataFrame(diagnostic_results)

print("\n" + "=" * 65)
print("NUMERICAL STABILITY SUMMARY")
print("=" * 65)

print(arima_diagnostics.round(6).to_string(index=False))

# Save diagnostic results
arima_diagnostics.to_csv(
    OUTPUT_DIR / "arima_numerical_diagnostics.csv",
    index=False
)

# ===== Notebook cell 80 (zero-based) =====
# Stage 2: Seasonal SARIMA parameter search

# Exclude the confirmed unstable non-seasonal fit
eligible_arima = valid_arima[
    valid_arima["Order"].apply(
        lambda order: order != (2, 2, 2)
    )
].copy()

# Retain two candidates for each differencing order
shortlisted_arima = (
    eligible_arima.sort_values("AIC")
    .groupby("d")
    .head(2)
    .sort_values(["d", "AIC"])
)

shortlisted_orders = shortlisted_arima["Order"].tolist()

# Combine non-seasonal and seasonal orders
stage2_candidates = list(
    product(shortlisted_orders, seasonal_pdq)
)

sarima_search_results = []
start_time = time.time()

print("=" * 65)
print("STAGE 2: SEASONAL SARIMA PARAMETER SEARCH")
print("=" * 65)

print("Shortlisted ARIMA orders:", shortlisted_orders)
print("Search observations:", len(search_train))
print("Candidate models:", len(stage2_candidates))
print()

for i, (order, seasonal_order) in enumerate(
    stage2_candidates, start=1
):

    try:
        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            model = SARIMAX(
                search_train,
                order=order,
                seasonal_order=seasonal_order,
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True
            )

            fitted = model.fit(
                disp=False,
                maxiter=100,
                low_memory=True
            )

        converged = fitted.mle_retvals.get(
            "converged", False
        )

        # Check numerical stability
        burn = max(fitted.loglikelihood_burn, 48)

        residuals = np.asarray(fitted.resid)[burn:]
        predictions = np.asarray(
            fitted.forecast(steps=24)
        )

        residual_std = np.std(residuals)

        # Broad screening limits for numerical failures
        stable = bool(
            np.isfinite(fitted.aic)
            and np.isfinite(fitted.llf)
            and not np.isclose(fitted.llf, 0)
            and np.isfinite(fitted.params).all()
            and np.isfinite(residuals).all()
            and np.isfinite(predictions).all()
            and residual_std < 10 * search_train.std()
            and np.max(np.abs(predictions))
                < 10 * search_train.abs().max()
        )

        sarima_search_results.append({
            "Order": order,
            "Seasonal_Order": seasonal_order,
            "d": order[1],
            "D": seasonal_order[1],
            "AIC": fitted.aic,
            "BIC": fitted.bic,
            "Log_Likelihood": fitted.llf,
            "Residual_STD": residual_std,
            "Converged": converged,
            "Stable": stable,
            "Warning_Count": len(caught),
            "Error": None
        })

        print(
            f"[{i:02d}/{len(stage2_candidates)}] "
            f"SARIMA{order}{seasonal_order} | "
            f"AIC: {fitted.aic:.2f} | "
            f"Converged: {converged} | "
            f"Stable: {stable}",
            flush=True
        )

    except Exception as e:

        sarima_search_results.append({
            "Order": order,
            "Seasonal_Order": seasonal_order,
            "d": order[1],
            "D": seasonal_order[1],
            "AIC": np.nan,
            "BIC": np.nan,
            "Converged": False,
            "Stable": False,
            "Error": str(e)
        })

        print(f"[{i:02d}] Failed: {e}", flush=True)

# Consolidate search results
sarima_search_df = pd.DataFrame(sarima_search_results)

# Retain converged and numerically stable models
valid_sarima = sarima_search_df[
    sarima_search_df["Converged"]
    & sarima_search_df["Stable"]
].sort_values("AIC").copy()

print("\n" + "=" * 65)
print("SEASONAL PARAMETER SEARCH SUMMARY")
print("=" * 65)

print("Models attempted:", len(sarima_search_df))
print("Converged models:", sarima_search_df["Converged"].sum())
print("Eligible models:", len(valid_sarima))
print("Excluded models:", len(sarima_search_df) - len(valid_sarima))

display_columns = [
    "Order", "Seasonal_Order", "AIC", "BIC",
    "Residual_STD", "Converged", "Stable"
]

print("\nTOP 10 ELIGIBLE SARIMA MODELS")
print(
    valid_sarima[display_columns]
    .head(10).round(4).to_string(index=False)
)

# Retain the best candidate for each differencing combination
print("\nBEST MODELS BY DIFFERENCING COMBINATION")

best_by_d_D = (
    valid_sarima.groupby(["d", "D"])
    .head(1)
    .sort_values(["d", "D"])
)

print(
    best_by_d_D[display_columns]
    .round(4).to_string(index=False)
)

print(
    "\nExecution time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

# Save complete search results
sarima_search_df.to_csv(
    OUTPUT_DIR / "sarima_parameter_search.csv",
    index=False
)

# ===== Notebook cell 83 (zero-based) =====
# Stage 3: Rolling-origin SARIMA validation (corrected)

import traceback

validation_candidates = pd.concat([
    best_by_d_D,
    valid_sarima.head(2)
]).drop_duplicates(
    subset=["Order", "Seasonal_Order"]
).reset_index(drop=True)

sarima_validation_results = []
sarima_validation_forecasts = {}

start_time = time.time()

print("=" * 65)
print("SARIMA ROLLING-ORIGIN VALIDATION")
print("=" * 65)

print("Candidate models:", len(validation_candidates))
print("Training observations:", len(search_train))
print("Validation observations:", len(sarima_validation))
print("Forecast horizon:", FORECAST_HORIZON)
print()

for i, row in validation_candidates.iterrows():

    order = row["Order"]
    seasonal_order = row["Seasonal_Order"]

    model_name = f"SARIMA{order}{seasonal_order}"

    print(
        f"[{i + 1}/{len(validation_candidates)}] "
        f"{model_name}",
        flush=True
    )

    try:

        # Fit using training observations only
        with warnings.catch_warnings():

            warnings.simplefilter("ignore")

            fitted = SARIMAX(
                search_train,
                order=order,
                seasonal_order=seasonal_order,
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True
            ).fit(
                disp=False,
                maxiter=100,
                low_memory=False
            )

        # Verify convergence
        converged = fitted.mle_retvals.get(
            "converged", False
        )

        if not converged:
            raise ValueError("Model did not converge.")

        validation_predictions = pd.Series(
            index=sarima_validation.index,
            dtype=float
        )

        # Rolling-origin forecasting
        for start in range(
            0, len(sarima_validation), FORECAST_HORIZON
        ):

            actual_block = sarima_validation.iloc[
                start:start + FORECAST_HORIZON
            ]

            # Forecast before accessing new observations
            predictions = fitted.forecast(
                steps=len(actual_block)
            )

            if not predictions.index.equals(actual_block.index):
                raise ValueError("Forecast index mismatch.")

            if not np.isfinite(predictions).all():
                raise ValueError("Non-finite forecast values.")

            validation_predictions.loc[
                actual_block.index
            ] = predictions.to_numpy()

            # Update model states without parameter refitting
            if start + FORECAST_HORIZON < len(sarima_validation):
                fitted = fitted.extend(actual_block)

        # Calculate validation metrics
        metrics = evaluate_forecast(
            sarima_validation,
            validation_predictions
        )

        sarima_validation_results.append({
            "Model": model_name,
            "Order": order,
            "Seasonal_Order": seasonal_order,
            "Screening_AIC": row["AIC"],
            **metrics,
            "Status": "Success"
        })

        sarima_validation_forecasts[
            model_name
        ] = validation_predictions

        print(
            f"MAE: {metrics['MAE']:.4f} | "
            f"RMSE: {metrics['RMSE']:.4f} | "
            f"sMAPE: {metrics['sMAPE (%)']:.4f}%",
            flush=True
        )

    except Exception as e:

        sarima_validation_results.append({
            "Model": model_name,
            "Order": order,
            "Seasonal_Order": seasonal_order,
            "Screening_AIC": row["AIC"],
            "Status": str(e)
        })

        print(f"Failed: {e}", flush=True)

        # Display detailed error information
        traceback.print_exc()

        # Stop early if the same implementation issue persists
        if isinstance(e, TypeError):
            print("Validation stopped for debugging.")
            break

# Consolidate validation results
sarima_validation_df = pd.DataFrame(
    sarima_validation_results
)

successful_validation = sarima_validation_df[
    sarima_validation_df["Status"] == "Success"
].copy()

print("\n" + "=" * 65)
print("VALIDATION PERFORMANCE SUMMARY")
print("=" * 65)

if not successful_validation.empty:

    successful_validation = successful_validation.sort_values(
        ["RMSE", "MAE", "Screening_AIC"]
    )

    print(
        successful_validation[
            [
                "Order", "Seasonal_Order",
                "Screening_AIC", "MAE",
                "RMSE", "MAPE (%)", "sMAPE (%)"
            ]
        ].round(4).to_string(index=False)
    )

    best_validation_model = successful_validation.iloc[0]

    print("\nBEST VALIDATION CONFIGURATION")
    print("Order:", best_validation_model["Order"])
    print("Seasonal order:",
          best_validation_model["Seasonal_Order"])
    print("Validation RMSE:",
          round(best_validation_model["RMSE"], 4))

else:
    print("No successful validation models.")

print("\nModels attempted:", len(sarima_validation_df))
print("Successful models:", len(successful_validation))
print("Failed models:",
      len(sarima_validation_df) - len(successful_validation))

print(
    "Execution time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

# Save validation results
sarima_validation_df.to_csv(
    OUTPUT_DIR / "sarima_validation_results.csv",
    index=False
)

pd.DataFrame(
    sarima_validation_forecasts
).to_csv(
    OUTPUT_DIR / "sarima_validation_forecasts.csv"
)

# ===== Notebook cell 86 (zero-based) =====
# Fit the selected SARIMA model on full training data

selected_order = tuple(
    best_validation_model["Order"]
)

selected_seasonal_order = tuple(
    best_validation_model["Seasonal_Order"]
)

start_time = time.time()

print("=" * 65)
print("FINAL SARIMA MODEL ESTIMATION")
print("=" * 65)

print("Selected order:", selected_order)
print("Selected seasonal order:", selected_seasonal_order)

print("\nTRAINING DATA")
print("Observations:", len(train_clean))
print("Training start:", train_clean.index.min())
print("Training end:", train_clean.index.max())
print("Missing values:", train_clean.isna().sum())

print(
    "Test set remains separate:",
    train_clean.index.max() < test.index.min()
)

print("\nFitting final SARIMA model...", flush=True)

# Define final model
final_sarima_model = SARIMAX(
    train_clean,
    order=selected_order,
    seasonal_order=selected_seasonal_order,
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

# Estimate model parameters
with warnings.catch_warnings(record=True) as caught:

    warnings.simplefilter("always")

    final_sarima_fit = final_sarima_model.fit(
        disp=False,
        maxiter=100,
        low_memory=True
    )

# Model convergence
final_sarima_converged = (
    final_sarima_fit.mle_retvals.get("converged", False)
)

print("\n" + "=" * 65)
print("FINAL MODEL SUMMARY")
print("=" * 65)

print(final_sarima_fit.summary())

print("\nESTIMATION CHECKS")
print("Converged:", final_sarima_converged)
print("AIC:", round(final_sarima_fit.aic, 4))
print("BIC:", round(final_sarima_fit.bic, 4))
print("Log-likelihood:", round(final_sarima_fit.llf, 4))

print(
    "Finite parameters:",
    np.isfinite(final_sarima_fit.params).all()
)

print("Warnings captured:", len(caught))

for warning in caught:
    print(
        warning.category.__name__,
        ":", str(warning.message)
    )

# Preliminary residual stability check
burn = max(
    final_sarima_fit.loglikelihood_burn, 48
)

final_sarima_residuals = (
    final_sarima_fit.resid.iloc[burn:].copy()
)

print("\nPRELIMINARY RESIDUAL CHECKS")
print("Residual observations:", len(final_sarima_residuals))
print("Residual mean:", final_sarima_residuals.mean())
print("Residual standard deviation:",
      final_sarima_residuals.std())

print(
    "Finite residuals:",
    np.isfinite(final_sarima_residuals).all()
)

# Save estimated coefficients
sarima_coefficients = pd.DataFrame({
    "Coefficient": final_sarima_fit.params,
    "Standard_Error": final_sarima_fit.bse,
    "P_Value": final_sarima_fit.pvalues
})

sarima_coefficients.to_csv(
    OUTPUT_DIR / "final_sarima_coefficients.csv"
)

# Save model summary
with open(
    OUTPUT_DIR / "final_sarima_summary.txt",
    "w"
) as f:
    f.write(final_sarima_fit.summary().as_text())

print(
    "\nExecution time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

print("\nFinal SARIMA estimation completed.")

# ===== Notebook cell 89 (zero-based) =====
# SARIMA residual diagnostics

from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
from scipy import stats

residuals = final_sarima_residuals.dropna().copy()

print("=" * 65)
print("SARIMA RESIDUAL DIAGNOSTICS")
print("=" * 65)

# 1. Descriptive residual statistics
residual_summary = pd.DataFrame({
    "Statistic": [
        "Observations",
        "Mean",
        "Standard deviation",
        "Median",
        "Minimum",
        "Maximum",
        "Skewness",
        "Excess kurtosis"
    ],
    "Value": [
        len(residuals),
        residuals.mean(),
        residuals.std(),
        residuals.median(),
        residuals.min(),
        residuals.max(),
        residuals.skew(),
        residuals.kurt()
    ]
})

print("\nRESIDUAL DESCRIPTIVE STATISTICS")
print(residual_summary.round(6).to_string(index=False))

# 2. Ljung-Box autocorrelation test
diagnostic_lags = [12, 24, 48, 168]

# Estimated AR and MA coefficients: p + q + P + Q
model_df = (
    selected_order[0]
    + selected_order[2]
    + selected_seasonal_order[0]
    + selected_seasonal_order[2]
)

ljung_box_results = acorr_ljungbox(
    residuals,
    lags=diagnostic_lags,
    model_df=model_df,
    return_df=True
)

ljung_box_results.index.name = "Lag"

ljung_box_results["Decision"] = np.where(
    ljung_box_results["lb_pvalue"] < 0.05,
    "Reject H0",
    "Fail to reject H0"
)

print("\nLJUNG-BOX TEST")
print("H0: No residual autocorrelation up to the tested lag")
print("Significance level: 0.05")
print("Model degrees of freedom:", model_df)

print(ljung_box_results.to_string())

# 3. Residual autocorrelation at important lags
residual_acf = acf(
    residuals,
    nlags=336,
    fft=True
)

important_lags = [1, 2, 12, 24, 48, 72, 168, 336]

residual_acf_summary = pd.DataFrame({
    "Lag": important_lags,
    "Autocorrelation": [
        residual_acf[lag] for lag in important_lags
    ]
})

confidence_limit = 1.96 / np.sqrt(len(residuals))

residual_acf_summary["Outside_Approx_95_CI"] = (
    residual_acf_summary["Autocorrelation"].abs()
    > confidence_limit
)

print("\nRESIDUAL AUTOCORRELATION")
print(
    residual_acf_summary.round(6)
    .to_string(index=False)
)

print(
    "\nApproximate 95% confidence limits:",
    round(-confidence_limit, 6),
    "to",
    round(confidence_limit, 6)
)

# 4. Jarque-Bera normality test
jb_stat, jb_pvalue = stats.jarque_bera(residuals)

print("\nJARQUE-BERA NORMALITY TEST")
print("Statistic:", round(jb_stat, 4))
print("P-value:", jb_pvalue)

print(
    "Decision:",
    "Reject normality"
    if jb_pvalue < 0.05
    else "Fail to reject normality"
)

# 5. Residual diagnostic plots
fig, axes = plt.subplots(3, 2, figsize=(16, 14))

# Residual time series
axes[0, 0].plot(
    residuals.index,
    residuals,
    linewidth=0.5,
    color="steelblue"
)

axes[0, 0].axhline(0, color="black", linestyle="--")
axes[0, 0].set_title("SARIMA Residual Time Series")
axes[0, 0].set_ylabel("Residual (kW)")

# Residual distribution
axes[0, 1].hist(
    residuals,
    bins=60,
    density=True,
    color="steelblue",
    alpha=0.7,
    edgecolor="white"
)

x = np.linspace(
    residuals.min(),
    residuals.max(),
    300
)

axes[0, 1].plot(
    x,
    stats.norm.pdf(
        x,
        residuals.mean(),
        residuals.std()
    ),
    color="red",
    linewidth=2,
    label="Normal distribution"
)

axes[0, 1].set_title("Residual Distribution")
axes[0, 1].set_xlabel("Residual (kW)")
axes[0, 1].legend()

# Short-term residual autocorrelation
plot_acf(
    residuals,
    lags=48,
    zero=False,
    fft=True,
    bartlett_confint=False,
    ax=axes[1, 0]
)

axes[1, 0].set_title("Residual ACF: First 48 Hours")

# Extended residual autocorrelation
plot_acf(
    residuals,
    lags=336,
    zero=False,
    fft=True,
    bartlett_confint=False,
    ax=axes[1, 1]
)

axes[1, 1].axvline(
    24, color="orange", linestyle="--",
    label="Daily lag"
)

axes[1, 1].axvline(
    168, color="red", linestyle="--",
    label="Weekly lag"
)

axes[1, 1].set_title("Residual ACF: First 336 Hours")
axes[1, 1].legend()

# Normal Q-Q plot
stats.probplot(
    residuals,
    dist="norm",
    plot=axes[2, 0]
)

axes[2, 0].set_title("Normal Q-Q Plot")

# Rolling residual standard deviation
rolling_std = residuals.rolling(168).std()

axes[2, 1].plot(
    rolling_std.index,
    rolling_std,
    color="darkorange",
    linewidth=0.8
)

axes[2, 1].axhline(
    residuals.std(),
    color="black",
    linestyle="--",
    label="Overall standard deviation"
)

axes[2, 1].set_title(
    "Rolling Residual Standard Deviation (168 Hours)"
)

axes[2, 1].set_ylabel("Standard deviation (kW)")
axes[2, 1].legend()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "sarima_residual_diagnostics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 6. Save diagnostic results
residual_summary.to_csv(
    OUTPUT_DIR / "sarima_residual_summary.csv",
    index=False
)

ljung_box_results.to_csv(
    OUTPUT_DIR / "sarima_ljung_box_results.csv"
)

residual_acf_summary.to_csv(
    OUTPUT_DIR / "sarima_residual_acf.csv",
    index=False
)

print("\nResidual diagnostics completed.")
print("Diagnostic figure and tables saved.")

# ===== Notebook cell 92 (zero-based) =====
# SARIMA rolling-origin test forecasting

start_time = time.time()

print("=" * 65)
print("SARIMA ROLLING-ORIGIN TEST FORECASTING")
print("=" * 65)

print("Selected order:", selected_order)
print("Seasonal order:", selected_seasonal_order)
print("Training observations:", len(train_clean))
print("Test observations:", len(test))
print("Forecast horizon:", FORECAST_HORIZON)

# Verify final model convergence
assert final_sarima_converged, "Final model did not converge."

# Verify chronological separation
assert train_clean.index.max() < test.index.min()

# Reconstruct model states using estimated parameters
# No additional parameter optimisation is performed

print("\nReconstructing model states...", flush=True)

sarima_state = final_sarima_model.filter(
    final_sarima_fit.params,
    low_memory=False
)

print("Model states reconstructed successfully.")

# Initialise forecast series
sarima_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="SARIMA"
)

daily_sarima_results = []

print("\nDAILY FORECAST RESULTS")

# Rolling-origin forecasting
for start in range(0, len(test), FORECAST_HORIZON):

    actual_block = test.iloc[
        start:start + FORECAST_HORIZON
    ]

    # Generate forecasts before updating with actual values
    predictions = sarima_state.forecast(
        steps=len(actual_block)
    )

    # Validate forecast alignment
    assert predictions.index.equals(actual_block.index), \
        "Forecast index mismatch."

    assert np.isfinite(predictions).all(), \
        "Non-finite forecast values."

    sarima_forecast.loc[
        actual_block.index
    ] = predictions.to_numpy()

    # Daily forecast evaluation
    daily_metrics = evaluate_forecast(
        actual_block,
        predictions
    )

    daily_sarima_results.append({
        "Date": actual_block.index[0].date(),
        **daily_metrics
    })

    print(
        f"Day {start // FORECAST_HORIZON + 1:02d} | "
        f"{actual_block.index[0].date()} | "
        f"MAE: {daily_metrics['MAE']:.4f} | "
        f"RMSE: {daily_metrics['RMSE']:.4f}",
        flush=True
    )

    # Update states only after observations become available
    if start + FORECAST_HORIZON < len(test):
        sarima_state = sarima_state.extend(actual_block)

# Overall forecast evaluation
sarima_metrics = evaluate_forecast(
    test,
    sarima_forecast
)

# Store forecasts alongside benchmark forecasts
forecast_results["SARIMA"] = sarima_forecast

# Add SARIMA to the model comparison table
model_results.loc["SARIMA"] = sarima_metrics

# Daily performance table
daily_sarima_df = pd.DataFrame(daily_sarima_results)

print("\n" + "=" * 65)
print("SARIMA TEST PERFORMANCE")
print("=" * 65)

for metric, value in sarima_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nFORECAST VALIDATION CHECKS")

print("Forecast observations:", len(sarima_forecast))
print("Missing forecasts:", sarima_forecast.isna().sum())
print("Forecast origins:", len(daily_sarima_df))
print("Index aligned:", sarima_forecast.index.equals(test.index))
print("Minimum forecast:", sarima_forecast.min())
print("Maximum forecast:", sarima_forecast.max())
print("Negative forecasts:", (sarima_forecast < 0).sum())

print("\nMODEL COMPARISON")

print(
    model_results.sort_values("RMSE")
    .round(4).to_string()
)

# Save results
daily_sarima_df.to_csv(
    OUTPUT_DIR / "sarima_daily_test_results.csv",
    index=False
)

forecast_results[["Actual", "SARIMA"]].to_csv(
    OUTPUT_DIR / "sarima_test_forecasts.csv"
)

model_results.to_csv(
    OUTPUT_DIR / "model_comparison_results.csv"
)

print(
    "\nExecution time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

print("\nSARIMA test forecasting completed.")

# ===== Notebook cell 95 (zero-based) =====
# SARIMA forecast visualisation and benchmark comparison

print("=" * 65)
print("SARIMA FORECAST VISUALISATION")
print("=" * 65)

# Calculate forecast errors
sarima_test_errors = test - sarima_forecast

# Calculate percentage improvements over benchmarks
benchmark_names = [
    "Naive",
    "Seasonal_Naive",
    "Weekly_Naive"
]

sarima_improvement = (
    model_results.loc[benchmark_names]
    .subtract(model_results.loc["SARIMA"], axis=1)
    .divide(model_results.loc[benchmark_names])
    * 100
)

print("\nSARIMA IMPROVEMENT OVER BENCHMARKS (%)")
print(sarima_improvement.round(2).to_string())

print("\nTEST FORECAST ERROR STATISTICS")
print("Mean error:", round(sarima_test_errors.mean(), 4))
print("Error standard deviation:",
      round(sarima_test_errors.std(), 4))

print("Maximum absolute error:",
      round(sarima_test_errors.abs().max(), 4))

print("Maximum actual demand:", round(test.max(), 4))
print("Maximum predicted demand:",
      round(sarima_forecast.max(), 4))

# Create diagnostic figure
fig, axes = plt.subplots(3, 2, figsize=(18, 15))

# 1. Complete test period
axes[0, 0].plot(
    test.index, test,
    color="black", linewidth=1,
    label="Actual"
)

axes[0, 0].plot(
    sarima_forecast.index, sarima_forecast,
    color="royalblue", linewidth=1.2,
    label="SARIMA"
)

axes[0, 0].set_title("Actual vs SARIMA: Full Test Period")
axes[0, 0].set_ylabel("Electricity demand (kW)")
axes[0, 0].legend()

# 2. First seven days
zoom_hours = 168

axes[0, 1].plot(
    test.iloc[:zoom_hours],
    color="black", linewidth=1.2,
    label="Actual"
)

axes[0, 1].plot(
    sarima_forecast.iloc[:zoom_hours],
    color="royalblue", linewidth=1.3,
    label="SARIMA"
)

axes[0, 1].set_title("Actual vs SARIMA: First Seven Days")
axes[0, 1].set_ylabel("Electricity demand (kW)")
axes[0, 1].legend()

# 3. Test forecast errors
axes[1, 0].plot(
    sarima_test_errors.index,
    sarima_test_errors,
    color="darkorange",
    linewidth=1
)

axes[1, 0].axhline(
    0, color="black", linestyle="--"
)

axes[1, 0].set_title("SARIMA Test Forecast Errors")
axes[1, 0].set_ylabel("Actual - Predicted (kW)")

# 4. Actual versus predicted scatter plot
axes[1, 1].scatter(
    test,
    sarima_forecast,
    alpha=0.5,
    color="steelblue",
    s=20
)

plot_min = min(test.min(), sarima_forecast.min())
plot_max = max(test.max(), sarima_forecast.max())

axes[1, 1].plot(
    [plot_min, plot_max],
    [plot_min, plot_max],
    color="red",
    linestyle="--",
    label="Perfect prediction"
)

axes[1, 1].set_title("Actual vs Predicted Demand")
axes[1, 1].set_xlabel("Actual demand (kW)")
axes[1, 1].set_ylabel("Predicted demand (kW)")
axes[1, 1].legend()

# 5. Daily forecasting performance
daily_dates = pd.to_datetime(daily_sarima_df["Date"])

axes[2, 0].bar(
    daily_dates,
    daily_sarima_df["RMSE"],
    color="steelblue",
    label="Daily RMSE"
)

axes[2, 0].axhline(
    sarima_metrics["RMSE"],
    color="red",
    linestyle="--",
    label="Overall RMSE"
)

axes[2, 0].set_title("Daily SARIMA Forecast Accuracy")
axes[2, 0].set_ylabel("RMSE (kW)")
axes[2, 0].legend()

# 6. Benchmark comparison
comparison = model_results.loc[
    benchmark_names + ["SARIMA"],
    ["MAE", "RMSE"]
].sort_values("RMSE")

comparison.plot(
    kind="bar",
    ax=axes[2, 1],
    color=["steelblue", "darkorange"],
    rot=15
)

axes[2, 1].set_title("SARIMA vs Benchmark Models")
axes[2, 1].set_ylabel("Forecast error (kW)")
axes[2, 1].set_xlabel("Model")

# Format date axes
for ax in [
    axes[0, 0],
    axes[0, 1],
    axes[1, 0],
    axes[2, 0]
]:
    ax.tick_params(axis="x", rotation=30)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "sarima_forecast_visualisation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save improvement table
sarima_improvement.to_csv(
    OUTPUT_DIR / "sarima_benchmark_improvement.csv"
)

# Save forecast errors
pd.DataFrame({
    "Actual": test,
    "Predicted": sarima_forecast,
    "Error": sarima_test_errors,
    "Absolute_Error": sarima_test_errors.abs()
}).to_csv(
    OUTPUT_DIR / "sarima_test_errors.csv"
)

print("\nSARIMA forecast visualisation completed.")
print("Figure and comparison tables saved.")

# ===== Notebook cell 98 (zero-based) =====
# Prepare SARIMAX exogenous variables

print("=" * 65)
print("SARIMAX EXOGENOUS VARIABLE PREPARATION")
print("=" * 65)

WEEKLY_PERIOD = 168
FOURIER_K = 3

# Construct deterministic calendar-based features
def create_sarimax_exog(index):

    exog = pd.DataFrame(index=index)

    # Hour within the week: Monday 00:00 = 0
    hour_of_week = (
        index.dayofweek * 24 + index.hour
    )

    # Weekend indicator
    exog["Weekend"] = (
        index.dayofweek >= 5
    ).astype(float)

    # Weekly Fourier features
    for k in range(1, FOURIER_K + 1):

        angle = (
            2 * np.pi * k
            * hour_of_week / WEEKLY_PERIOD
        )

        exog[f"Weekly_Sin_{k}"] = np.sin(angle)
        exog[f"Weekly_Cos_{k}"] = np.cos(angle)

    return exog.astype(float)


# Full training and test explanatory variables
exog_train = create_sarimax_exog(train_clean.index)
exog_test = create_sarimax_exog(test.index)

# Model development and validation explanatory variables
exog_development = create_sarimax_exog(
    sarima_train.index
)

exog_validation = create_sarimax_exog(
    sarima_validation.index
)

# Parameter screening explanatory variables
exog_search = create_sarimax_exog(
    search_train.index
)

print("\nEXOGENOUS FEATURES")

for i, column in enumerate(exog_train.columns, start=1):
    print(f"{i}. {column}")

print("\nDATASET DIMENSIONS")

print("Full training:", exog_train.shape)
print("Model development:", exog_development.shape)
print("Search training:", exog_search.shape)
print("Validation:", exog_validation.shape)
print("Test:", exog_test.shape)

print("\nFIRST FIVE TRAINING OBSERVATIONS")
print(exog_train.head().round(4).to_string())

print("\nFIRST FIVE TEST OBSERVATIONS")
print(exog_test.head().round(4).to_string())

print("\nEXOGENOUS VARIABLE SUMMARY")
print(exog_train.describe().round(4).to_string())

# Validation checks
print("\nVALIDATION CHECKS")

print(
    "Training index aligned:",
    exog_train.index.equals(train_clean.index)
)

print(
    "Test index aligned:",
    exog_test.index.equals(test.index)
)

print(
    "Validation index aligned:",
    exog_validation.index.equals(
        sarima_validation.index
    )
)

print(
    "Search index aligned:",
    exog_search.index.equals(search_train.index)
)

print(
    "Missing training values:",
    exog_train.isna().sum().sum()
)

print(
    "Missing test values:",
    exog_test.isna().sum().sum()
)

print(
    "Consistent feature columns:",
    exog_train.columns.equals(exog_test.columns)
)

print(
    "Finite training features:",
    np.isfinite(exog_train.to_numpy()).all()
)

print(
    "Finite test features:",
    np.isfinite(exog_test.to_numpy()).all()
)

print(
    "Training matrix rank:",
    np.linalg.matrix_rank(exog_train.to_numpy())
)

print("Number of features:", exog_train.shape[1])

# Save explanatory variables
exog_train.to_csv(
    OUTPUT_DIR / "sarimax_training_exog.csv"
)

exog_test.to_csv(
    OUTPUT_DIR / "sarimax_test_exog.csv"
)

print("\nSARIMAX exogenous variable preparation completed.")

# ===== Notebook cell 101 (zero-based) =====
# Initial SARIMAX model estimation

start_time = time.time()

print("=" * 65)
print("INITIAL SARIMAX MODEL ESTIMATION")
print("=" * 65)

sarimax_order = selected_order
sarimax_seasonal_order = selected_seasonal_order

print("Non-seasonal order:", sarimax_order)
print("Seasonal order:", sarimax_seasonal_order)
print("Training observations:", len(search_train))
print("Exogenous variables:", exog_search.shape[1])

print("\nTRAINING PERIOD")
print("Start:", search_train.index.min())
print("End:", search_train.index.max())

# Verify alignment and chronological separation
assert search_train.index.equals(exog_search.index)
assert search_train.index.max() < sarima_validation.index.min()
assert np.isfinite(exog_search.to_numpy()).all()

# Check feature rank after seasonal differencing
differenced_exog = exog_search.diff(24).dropna()

print("\nEXOGENOUS MATRIX CHECKS")
print("Original matrix rank:",
      np.linalg.matrix_rank(exog_search.to_numpy()))

print("Seasonally differenced matrix rank:",
      np.linalg.matrix_rank(differenced_exog.to_numpy()))

print("\nFitting SARIMAX model...", flush=True)

# Define SARIMAX model
initial_sarimax_model = SARIMAX(
    search_train,
    exog=exog_search,
    order=sarimax_order,
    seasonal_order=sarimax_seasonal_order,
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

# Estimate parameters
with warnings.catch_warnings(record=True) as caught:

    warnings.simplefilter("always")

    initial_sarimax_fit = initial_sarimax_model.fit(
        disp=False,
        maxiter=150,
        low_memory=False
    )

# Model summary
print("\n" + "=" * 65)
print("INITIAL SARIMAX MODEL SUMMARY")
print("=" * 65)

print(initial_sarimax_fit.summary())

# Convergence and numerical stability
initial_sarimax_converged = (
    initial_sarimax_fit.mle_retvals.get(
        "converged", False
    )
)

print("\nESTIMATION CHECKS")
print("Converged:", initial_sarimax_converged)
print("Estimated parameters:",
      len(initial_sarimax_fit.params))

print("AIC:", round(initial_sarimax_fit.aic, 4))
print("BIC:", round(initial_sarimax_fit.bic, 4))

print("Log-likelihood:",
      round(initial_sarimax_fit.llf, 4))

print("Finite parameters:",
      np.isfinite(initial_sarimax_fit.params).all())

# Exogenous coefficient analysis
sarimax_exog_coefficients = pd.DataFrame({
    "Coefficient": initial_sarimax_fit.params,
    "Standard_Error": initial_sarimax_fit.bse,
    "P_Value": initial_sarimax_fit.pvalues
}).loc[exog_search.columns].copy()

sarimax_exog_coefficients["Significant_5%"] = (
    sarimax_exog_coefficients["P_Value"] < 0.05
)

print("\nEXOGENOUS COEFFICIENT ANALYSIS")
print(
    sarimax_exog_coefficients.round(6).to_string()
)

print(
    "\nSignificant exogenous variables:",
    sarimax_exog_coefficients["Significant_5%"].sum(),
    "out of",
    len(sarimax_exog_coefficients)
)

# Compare AIC with matching SARIMA screening model
sarima_reference_aic = 2724.2555

aic_difference = (
    sarima_reference_aic - initial_sarimax_fit.aic
)

print("\nINFORMATION CRITERIA COMPARISON")
print("SARIMA screening AIC:", sarima_reference_aic)
print("SARIMAX screening AIC:",
      round(initial_sarimax_fit.aic, 4))

print("AIC reduction:", round(aic_difference, 4))

# Estimation warnings
print("\nWARNINGS")
print("Warnings captured:", len(caught))

for warning in caught:
    print(
        warning.category.__name__,
        ":", str(warning.message)
    )

# Preliminary residual checks
burn = max(initial_sarimax_fit.loglikelihood_burn, 48)

initial_sarimax_residuals = (
    initial_sarimax_fit.resid.iloc[burn:].copy()
)

print("\nPRELIMINARY RESIDUAL CHECKS")
print("Residual mean:",
      round(initial_sarimax_residuals.mean(), 6))

print("Residual standard deviation:",
      round(initial_sarimax_residuals.std(), 6))

print("Finite residuals:",
      np.isfinite(initial_sarimax_residuals).all())

# Save coefficient results
sarimax_exog_coefficients.to_csv(
    OUTPUT_DIR / "initial_sarimax_exog_coefficients.csv"
)

with open(
    OUTPUT_DIR / "initial_sarimax_summary.txt", "w"
) as f:
    f.write(initial_sarimax_fit.summary().as_text())

print(
    "\nExecution time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

print("\nInitial SARIMAX estimation completed.")

# ===== Notebook cell 104 (zero-based) =====
# SARIMAX rolling-origin validation

start_time = time.time()

print("=" * 65)
print("SARIMAX ROLLING-ORIGIN VALIDATION")
print("=" * 65)

print("Order:", sarimax_order)
print("Seasonal order:", sarimax_seasonal_order)
print("Training observations:", len(search_train))
print("Validation observations:", len(sarima_validation))
print("Forecast horizon:", FORECAST_HORIZON)
print("Exogenous variables:", exog_validation.shape[1])

# Verify estimation and data alignment
assert initial_sarimax_converged
assert search_train.index.equals(exog_search.index)
assert sarima_validation.index.equals(exog_validation.index)
assert search_train.index.max() < sarima_validation.index.min()
assert sarima_validation.index.max() < test.index.min()

# Reuse estimated parameters and model states
sarimax_validation_state = initial_sarimax_fit

# Initialise validation forecasts
sarimax_validation_forecast = pd.Series(
    index=sarima_validation.index,
    dtype=float,
    name="SARIMAX"
)

daily_sarimax_validation_results = []

print("\nDAILY VALIDATION RESULTS")

for start in range(
    0, len(sarima_validation), FORECAST_HORIZON
):

    # Actual observations for evaluation
    actual_block = sarima_validation.iloc[
        start:start + FORECAST_HORIZON
    ]

    # Calendar features known at forecast origin
    exog_block = exog_validation.loc[
        actual_block.index
    ]

    # Generate forecasts before observing actual demand
    predictions = sarimax_validation_state.forecast(
        steps=len(actual_block),
        exog=exog_block
    )

    # Forecast verification
    assert predictions.index.equals(actual_block.index)
    assert np.isfinite(predictions).all()

    sarimax_validation_forecast.loc[
        actual_block.index
    ] = predictions.to_numpy()

    # Daily accuracy
    daily_metrics = evaluate_forecast(
        actual_block,
        predictions
    )

    daily_sarimax_validation_results.append({
        "Date": actual_block.index[0].date(),
        **daily_metrics
    })

    print(
        f"Day {start // FORECAST_HORIZON + 1:02d} | "
        f"{actual_block.index[0].date()} | "
        f"MAE: {daily_metrics['MAE']:.4f} | "
        f"RMSE: {daily_metrics['RMSE']:.4f}",
        flush=True
    )

    # Update states after actual demand becomes available
    if start + FORECAST_HORIZON < len(sarima_validation):

        sarimax_validation_state = (
            sarimax_validation_state.extend(
                actual_block,
                exog=exog_block
            )
        )

# Overall validation accuracy
sarimax_validation_metrics = evaluate_forecast(
    sarima_validation,
    sarimax_validation_forecast
)

daily_sarimax_validation_df = pd.DataFrame(
    daily_sarimax_validation_results
)

print("\n" + "=" * 65)
print("SARIMAX VALIDATION PERFORMANCE")
print("=" * 65)

for metric, value in sarimax_validation_metrics.items():
    print(f"{metric}: {value:.4f}")

# Compare with selected SARIMA validation results
sarimax_validation_comparison = pd.DataFrame({
    "SARIMA": {
        "MAE": 0.5442,
        "RMSE": 0.7516,
        "MAPE (%)": 67.0136,
        "sMAPE (%)": 47.2390
    },
    "SARIMAX": sarimax_validation_metrics
}).T

print("\nVALIDATION MODEL COMPARISON")
print(
    sarimax_validation_comparison
    .round(4).to_string()
)

# Percentage improvement over SARIMA
sarimax_validation_improvement = (
    (
        sarimax_validation_comparison.loc["SARIMA"]
        - sarimax_validation_comparison.loc["SARIMAX"]
    )
    / sarimax_validation_comparison.loc["SARIMA"]
    * 100
)

print("\nSARIMAX IMPROVEMENT OVER SARIMA (%)")
print(
    sarimax_validation_improvement
    .round(2).to_string()
)

print("\nFORECAST VALIDATION CHECKS")
print("Forecast observations:",
      len(sarimax_validation_forecast))

print("Missing forecasts:",
      sarimax_validation_forecast.isna().sum())

print("Forecast origins:",
      len(daily_sarimax_validation_df))

print("Index aligned:",
      sarimax_validation_forecast.index.equals(
          sarima_validation.index
      ))

print("Negative forecasts:",
      (sarimax_validation_forecast < 0).sum())

print("Minimum forecast:",
      sarimax_validation_forecast.min())

print("Maximum forecast:",
      sarimax_validation_forecast.max())

print("Test set remains separate:",
      sarima_validation.index.max() < test.index.min())

# Save validation results
sarimax_validation_comparison.to_csv(
    OUTPUT_DIR / "sarimax_validation_comparison.csv"
)

sarimax_validation_improvement.to_csv(
    OUTPUT_DIR / "sarimax_validation_improvement.csv",
    header=["Improvement_Percentage"]
)

daily_sarimax_validation_df.to_csv(
    OUTPUT_DIR / "sarimax_daily_validation_results.csv",
    index=False
)

pd.DataFrame({
    "Actual": sarima_validation,
    "SARIMAX": sarimax_validation_forecast
}).to_csv(
    OUTPUT_DIR / "sarimax_validation_forecasts.csv"
)

print(
    "\nExecution time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

print("\nSARIMAX rolling-origin validation completed.")

# ===== Notebook cell 107 (zero-based) =====
# Final SARIMAX model estimation

start_time = time.time()

print("=" * 65)
print("FINAL SARIMAX MODEL ESTIMATION")
print("=" * 65)

print("Selected order:", sarimax_order)
print("Seasonal order:", sarimax_seasonal_order)
print("Exogenous variables:", exog_train.shape[1])

print("\nTRAINING DATA")
print("Observations:", len(train_clean))
print("Training start:", train_clean.index.min())
print("Training end:", train_clean.index.max())
print("Missing target values:", train_clean.isna().sum())
print("Missing exogenous values:",
      exog_train.isna().sum().sum())

# Verify data alignment
assert train_clean.index.equals(exog_train.index)
assert train_clean.index.max() < test.index.min()
assert np.isfinite(exog_train.to_numpy()).all()

print("Test set remains separate:", True)

print("\nFitting final SARIMAX model...", flush=True)

# Define final SARIMAX model
final_sarimax_model = SARIMAX(
    train_clean,
    exog=exog_train,
    order=sarimax_order,
    seasonal_order=sarimax_seasonal_order,
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

# Estimate model parameters
with warnings.catch_warnings(record=True) as caught:

    warnings.simplefilter("always")

    final_sarimax_fit = final_sarimax_model.fit(
        disp=False,
        maxiter=150,
        low_memory=True
    )

# Model convergence
final_sarimax_converged = (
    final_sarimax_fit.mle_retvals.get(
        "converged", False
    )
)

print("\n" + "=" * 65)
print("FINAL SARIMAX MODEL SUMMARY")
print("=" * 65)

print(final_sarimax_fit.summary())

print("\nESTIMATION CHECKS")
print("Converged:", final_sarimax_converged)
print("Estimated parameters:",
      len(final_sarimax_fit.params))

print("AIC:", round(final_sarimax_fit.aic, 4))
print("BIC:", round(final_sarimax_fit.bic, 4))

print("Log-likelihood:",
      round(final_sarimax_fit.llf, 4))

print("Finite parameters:",
      np.isfinite(final_sarimax_fit.params).all())

# Extract estimated coefficients
final_sarimax_coefficients = pd.DataFrame({
    "Coefficient": final_sarimax_fit.params,
    "Standard_Error": final_sarimax_fit.bse,
    "P_Value": final_sarimax_fit.pvalues
})

final_sarimax_coefficients["Significant_5%"] = (
    final_sarimax_coefficients["P_Value"] < 0.05
)

# Extract exogenous coefficients
final_sarimax_exog_coefficients = (
    final_sarimax_coefficients
    .loc[exog_train.columns]
    .copy()
)

print("\nEXOGENOUS COEFFICIENT ANALYSIS")

print(
    final_sarimax_exog_coefficients
    .round(6).to_string()
)

print(
    "\nSignificant exogenous variables:",
    final_sarimax_exog_coefficients[
        "Significant_5%"
    ].sum(),
    "out of",
    exog_train.shape[1]
)

# Compare full-training information criteria
statistical_model_comparison = pd.DataFrame({
    "SARIMA": {
        "Parameters": len(final_sarima_fit.params),
        "AIC": final_sarima_fit.aic,
        "BIC": final_sarima_fit.bic,
        "Log_Likelihood": final_sarima_fit.llf
    },
    "SARIMAX": {
        "Parameters": len(final_sarimax_fit.params),
        "AIC": final_sarimax_fit.aic,
        "BIC": final_sarimax_fit.bic,
        "Log_Likelihood": final_sarimax_fit.llf
    }
}).T

print("\nFULL-TRAINING MODEL COMPARISON")

print(
    statistical_model_comparison
    .round(4).to_string()
)

# Report estimation warnings
print("\nESTIMATION WARNINGS")
print("Warnings captured:", len(caught))

for warning in caught:
    print(
        warning.category.__name__,
        ":", str(warning.message)
    )

# Preliminary residual checks
burn = max(
    final_sarimax_fit.loglikelihood_burn, 48
)

final_sarimax_residuals = (
    final_sarimax_fit.resid.iloc[burn:].copy()
)

print("\nPRELIMINARY RESIDUAL CHECKS")

print("Residual observations:",
      len(final_sarimax_residuals))

print("Residual mean:",
      round(final_sarimax_residuals.mean(), 6))

print("Residual standard deviation:",
      round(final_sarimax_residuals.std(), 6))

print("Finite residuals:",
      np.isfinite(final_sarimax_residuals).all())

# Save estimation results
final_sarimax_coefficients.to_csv(
    OUTPUT_DIR / "final_sarimax_coefficients.csv"
)

final_sarimax_exog_coefficients.to_csv(
    OUTPUT_DIR / "final_sarimax_exog_coefficients.csv"
)

statistical_model_comparison.to_csv(
    OUTPUT_DIR / "statistical_model_comparison.csv"
)

with open(
    OUTPUT_DIR / "final_sarimax_summary.txt",
    "w"
) as f:
    f.write(final_sarimax_fit.summary().as_text())

print(
    "\nExecution time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

print("\nFinal SARIMAX estimation completed.")

# ===== Notebook cell 108 (zero-based) =====
variables_to_check = [
    "time",
    "np",
    "pd",
    "df",
    "hourly",
    "train_clean",
    "test",
    "model_results",
    "final_sarima_fit",
    "exog_train",
    "initial_sarimax_fit",
    "sarimax_validation_forecast"
]

print("=" * 50)
print("RUNTIME RECOVERY CHECK")
print("=" * 50)

for variable in variables_to_check:
    print(
        variable, ":",
        "Available" if variable in globals()
        else "Not available"
    )

# ===== Notebook cell 109 (zero-based) =====
# Import libraries required for statistical modelling

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

from itertools import product
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Maintain consistent experimental settings
np.random.seed(42)
sns.set_theme(style="whitegrid")

# Reuse the existing project directories and dataset functions
download_dataset(DATA_URL, DATA_FILE)
df = load_dataset(DATA_FILE)

# Verify the dataset before continuing
print("Dataset verification")
print("-" * 50)

print("Dataset shape:", df.shape)
print("Start date:", df.index.min())
print("End date:", df.index.max())
print("Duplicate timestamps:", df.index.duplicated().sum())

print("\nMissing values:")
print(df.isna().sum())

print("\nFirst five observations:")
display(df.head())

# ===== Notebook cell 110 (zero-based) =====
# Recover original hourly aggregation

def resample_hourly(df, min_valid_minutes=48):

    aggregation = {
        "Global_active_power": "mean",
        "Global_reactive_power": "mean",
        "Voltage": "mean",
        "Global_intensity": "mean",
        "Sub_metering_1": lambda x: x.sum(min_count=1),
        "Sub_metering_2": lambda x: x.sum(min_count=1),
        "Sub_metering_3": lambda x: x.sum(min_count=1)
    }

    hourly = df.resample("1h").agg(aggregation)

    hourly["recorded_minutes"] = (
        df.resample("1h").size()
    )

    hourly["valid_minutes"] = (
        df["Global_active_power"]
        .resample("1h")
        .count()
    )

    hourly["coverage_percentage"] = (
        hourly["valid_minutes"] / 60
    ) * 100

    hourly.loc[
        hourly["valid_minutes"] < min_valid_minutes,
        list(aggregation.keys())
    ] = np.nan

    hourly = hourly.loc[
        hourly["recorded_minutes"] == 60
    ].copy()

    return hourly.asfreq("1h")


# Restore hourly dataset
hourly = resample_hourly(df)

print("=" * 60)
print("HOURLY DATASET RECOVERY")
print("=" * 60)

print("Original dataset shape:", df.shape)
print("Hourly dataset shape:", hourly.shape)
print("Hourly start date:", hourly.index.min())
print("Hourly end date:", hourly.index.max())
print("Frequency:", hourly.index.freq)

print("\nMissing hourly values:")
print(hourly.isna().sum())

print("\nValid target observations:",
      hourly["Global_active_power"].count())

print("Missing target observations:",
      hourly["Global_active_power"].isna().sum())

print("Average coverage (%):",
      round(hourly["coverage_percentage"].mean(), 4))

print("Duplicate timestamps:",
      hourly.index.duplicated().sum())

# Verify consistency with original results
assert len(hourly) == 34587
assert hourly["Global_active_power"].isna().sum() == 437
assert hourly.index.duplicated().sum() == 0

# Save hourly dataset permanently to Google Drive
hourly.to_pickle(DATA_DIR / "hourly_dataset.pkl")

hourly.to_csv(DATA_DIR / "hourly_dataset.csv")

print("\nHourly dataset saved to Google Drive.")

print("\nFirst five hourly observations:")
display(hourly.head())

print("\nHourly dataset recovery completed successfully.")

# ===== Notebook cell 111 (zero-based) =====
# Restore original forecasting configuration

FORECAST_HORIZON = 24
TEST_DAYS = 14
TEST_HOURS = TEST_DAYS * FORECAST_HORIZON

# Restore target time series
target = (
    hourly["Global_active_power"]
    .copy()
    .sort_index()
    .asfreq("h")
)

# Identify the final 14 complete calendar days
test_end = (
    target.index.max().normalize()
    - pd.Timedelta(hours=1)
)

test_start = (
    test_end - pd.Timedelta(hours=TEST_HOURS - 1)
)

# Recreate chronological training and test split
train = target.loc[target.index < test_start].copy()

test = target.loc[test_start:test_end].copy()

# Display recovery results
print("=" * 60)
print("TRAINING AND TEST DATASET RECOVERY")
print("=" * 60)

print("\nTRAINING DATASET")
print("Observations:", len(train))
print("Start date:", train.index.min())
print("End date:", train.index.max())
print("Missing values:", train.isna().sum())
print("Frequency:", train.index.freq)

print("\nTEST DATASET")
print("Observations:", len(test))
print("Start date:", test.index.min())
print("End date:", test.index.max())
print("Missing values:", test.isna().sum())
print("Frequency:", test.index.freq)

print("\nFORECASTING CONFIGURATION")
print("Forecast horizon:", FORECAST_HORIZON, "hours")
print("Test period:", TEST_DAYS, "days")
print("Forecast origins:", len(test) // FORECAST_HORIZON)

# Verify original split
assert len(train) == 34230
assert len(test) == 336
assert train.isna().sum() == 437
assert test.isna().sum() == 0
assert train.index.max() < test.index.min()
assert len(train.index.intersection(test.index)) == 0

print("\nAll validation checks passed.")

# Save recovered datasets to Google Drive
train.to_pickle(DATA_DIR / "train_original.pkl")
test.to_pickle(DATA_DIR / "test_dataset.pkl")

train.to_csv(DATA_DIR / "train_original.csv")
test.to_csv(DATA_DIR / "test_dataset.csv")

print("\nTraining and test datasets saved to Google Drive.")

print("\nDataset split recovery completed successfully.")

# ===== Notebook cell 112 (zero-based) =====
# Restore historical missing-value imputation

def impute_historical(series):

    filled = series.copy()

    methods = {
        "Weekly seasonal": 0,
        "Daily seasonal": 0,
        "Previous hour": 0
    }

    for i in range(len(filled)):

        if pd.isna(filled.iloc[i]):

            if i >= 168 and pd.notna(filled.iloc[i - 168]):

                filled.iloc[i] = filled.iloc[i - 168]
                methods["Weekly seasonal"] += 1

            elif i >= 24 and pd.notna(filled.iloc[i - 24]):

                filled.iloc[i] = filled.iloc[i - 24]
                methods["Daily seasonal"] += 1

            elif i >= 1 and pd.notna(filled.iloc[i - 1]):

                filled.iloc[i] = filled.iloc[i - 1]
                methods["Previous hour"] += 1

    return filled, methods


# Preserve original training observations
train_original = train.copy()

# Restore cleaned training series
train_clean, imputation_methods = impute_historical(
    train_original
)

print("=" * 60)
print("HISTORICAL IMPUTATION RECOVERY")
print("=" * 60)

print("Training observations:", len(train_clean))

print("Missing values before imputation:",
      train_original.isna().sum())

print("Missing values after imputation:",
      train_clean.isna().sum())

print("\nIMPUTATION METHODS")

for method, count in imputation_methods.items():
    print(f"{method}: {count}")

imputed_percentage = (
    train_original.isna().sum() / len(train_original)
) * 100

print(f"\nPercentage imputed: {imputed_percentage:.4f}%")

# Compare descriptive statistics
imputation_summary = pd.DataFrame({
    "Before imputation": train_original.describe(),
    "After imputation": train_clean.describe()
})

print("\nDESCRIPTIVE STATISTICS")
display(imputation_summary.round(4))

# Verify that observed values remain unchanged
observed_mask = train_original.notna()

observed_unchanged = train_clean.loc[observed_mask].equals(
    train_original.loc[observed_mask]
)

print("\nOriginal observed values preserved:",
      observed_unchanged)

print("Frequency:", train_clean.index.freq)

# Validate recovered training dataset
assert len(train_clean) == 34230
assert train_clean.isna().sum() == 0
assert observed_unchanged
assert train_clean.index.equals(train_original.index)
assert sum(imputation_methods.values()) == 437
assert imputation_methods["Weekly seasonal"] == 437

print("\nAll validation checks passed.")

# Save persistent backups
train_clean.to_pickle(DATA_DIR / "train_clean.pkl")
train_clean.to_csv(DATA_DIR / "train_clean.csv")

imputation_summary.to_csv(
    OUTPUT_DIR / "imputation_summary.csv"
)

print("\nCleaned training dataset saved to Google Drive.")

print("\nHistorical imputation recovery completed successfully.")

# ===== Notebook cell 113 (zero-based) =====
# Import libraries required for statistical modelling
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings

from itertools import product
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

np.random.seed(42)
sns.set_theme(style="whitegrid")

# Load datasets from the configured project directory
hourly = pd.read_pickle(DATA_DIR / "hourly_dataset.pkl")
train_original = pd.read_pickle(DATA_DIR / "train_original.pkl")
train_clean = pd.read_pickle(DATA_DIR / "train_clean.pkl")
test = pd.read_pickle(DATA_DIR / "test_dataset.pkl")

train = train_original.copy()
target = hourly["Global_active_power"].copy().asfreq("h")

# Define the forecasting configuration
FORECAST_HORIZON = 24
TEST_DAYS = 14
TEST_HOURS = FORECAST_HORIZON * TEST_DAYS

test_start = test.index.min()
test_end = test.index.max()

# Verify dataset integrity
assert hourly.shape == (34587, 10)
assert len(train_clean) == 34230
assert len(test) == TEST_HOURS
assert train_clean.isna().sum() == 0
assert test.isna().sum() == 0
assert train_clean.index.max() < test.index.min()

print("Dataset integrity checks")
print("-" * 50)

print("Hourly dataset shape:", hourly.shape)
print("Training observations:", len(train_clean))
print("Test observations:", len(test))
print("Training missing values:", train_clean.isna().sum())
print("Test missing values:", test.isna().sum())
print("Forecast horizon:", FORECAST_HORIZON)
print("Training end:", train_clean.index.max())
print("Test start:", test_start)
print("Test end:", test_end)

print("\nAll dataset validation checks passed.")

# ===== Notebook cell 114 (zero-based) =====
forecast_results.to_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results.to_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

# ===== Notebook cell 115 (zero-based) =====
# Restore selected SARIMA configuration

selected_order = (2, 0, 1)
selected_seasonal_order = (1, 1, 1, 24)

# Restore development and validation datasets

VALIDATION_DAYS = 14
VALIDATION_HOURS = 336

sarima_train = train_clean.iloc[:-VALIDATION_HOURS].copy()

sarima_validation = train_clean.iloc[-VALIDATION_HOURS:].copy()

SEARCH_DAYS = 90
SEARCH_HOURS = SEARCH_DAYS * 24

search_train = sarima_train.iloc[-SEARCH_HOURS:].copy()

# Create persistent model directory

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("FINAL SARIMA MODEL RECOVERY")
print("=" * 65)

print("Selected order:", selected_order)
print("Seasonal order:", selected_seasonal_order)
print("Training observations:", len(train_clean))
print("Development observations:", len(sarima_train))
print("Validation observations:", len(sarima_validation))
print("Search observations:", len(search_train))

# Re-estimate previously selected SARIMA model

start_time = time.time()

print("\nFitting final SARIMA model...", flush=True)

final_sarima_model = SARIMAX(
    train_clean,
    order=selected_order,
    seasonal_order=selected_seasonal_order,
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

with warnings.catch_warnings(record=True) as fit_warnings:

    warnings.simplefilter("always")

    final_sarima_fit = final_sarima_model.fit(
        disp=False,
        maxiter=100,
        low_memory=True
    )

final_sarima_converged = final_sarima_fit.mle_retvals.get(
    "converged", False
)

elapsed_minutes = (time.time() - start_time) / 60

# Restore model residuals

burn_in = max(
    final_sarima_fit.loglikelihood_burn,
    48
)

final_sarima_residuals = (
    final_sarima_fit.resid.iloc[burn_in:].copy()
)

print("\nMODEL RECOVERY RESULTS")

print("Converged:", final_sarima_converged)
print("AIC:", round(final_sarima_fit.aic, 4))
print("BIC:", round(final_sarima_fit.bic, 4))
print("Log-likelihood:", round(final_sarima_fit.llf, 4))
print("Number of parameters:", len(final_sarima_fit.params))
print("Residual observations:", len(final_sarima_residuals))
print("Residual mean:", round(final_sarima_residuals.mean(), 6))
print("Residual standard deviation:",
      round(final_sarima_residuals.std(), 6))

print(f"Estimation time: {elapsed_minutes:.2f} minutes")

# Restore coefficient table

final_sarima_coefficients = pd.DataFrame({
    "Coefficient": final_sarima_fit.params,
    "Standard_Error": final_sarima_fit.bse,
    "P_Value": final_sarima_fit.pvalues
})

final_sarima_coefficients["Significant_5%"] = (
    final_sarima_coefficients["P_Value"] < 0.05
)

print("\nMODEL COEFFICIENTS")
display(final_sarima_coefficients.round(6))

print("\nESTIMATION WARNINGS")

if fit_warnings:
    for warning in fit_warnings:
        print("-", str(warning.message))
else:
    print("No warnings.")

# Validate recovered model

assert final_sarima_converged
assert np.isfinite(final_sarima_fit.params).all()
assert np.isfinite(final_sarima_residuals).all()
assert len(final_sarima_residuals) == 34182

print("\nAll validation checks passed.")

# Save fitted model permanently

final_sarima_fit.save(
    str(MODEL_DIR / "final_sarima_fit.pkl")
)

final_sarima_fit.params.to_csv(
    MODEL_DIR / "final_sarima_parameters.csv"
)

final_sarima_coefficients.to_csv(
    OUTPUT_DIR / "final_sarima_coefficients.csv"
)

with open(
    OUTPUT_DIR / "final_sarima_summary.txt",
    "w"
) as f:
    f.write(final_sarima_fit.summary().as_text())

print("\nFitted SARIMA model saved to Google Drive.")

print("\nFinal SARIMA model recovery completed successfully.")

# ===== Notebook cell 116 (zero-based) =====
# Restore SARIMA rolling-origin test forecasts

start_time = time.time()

print("=" * 65)
print("SARIMA TEST FORECAST RECOVERY")
print("=" * 65)

# Restore full filtering state using estimated parameters

sarima_state = final_sarima_model.filter(
    final_sarima_fit.params,
    low_memory=False
)

# Initialise forecast storage

sarima_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="SARIMA"
)

daily_sarima_results = []

# Recreate rolling-origin forecasts

for start in range(0, len(test), FORECAST_HORIZON):

    actual_block = test.iloc[
        start:start + FORECAST_HORIZON
    ]

    # Forecast the next 24 hours

    predictions = sarima_state.forecast(
        steps=len(actual_block)
    )

    # Validate forecast alignment

    assert predictions.index.equals(actual_block.index)
    assert np.isfinite(predictions).all()

    sarima_forecast.loc[actual_block.index] = (
        predictions.to_numpy()
    )

    # Calculate daily performance

    daily_metrics = evaluate_forecast(
        actual_block,
        predictions
    )

    daily_sarima_results.append({
        "Date": actual_block.index[0].date(),
        **daily_metrics
    })

    # Update model state only after forecasting

    if start + FORECAST_HORIZON < len(test):

        sarima_state = sarima_state.extend(
            actual_block
        )

# Restore daily evaluation results

daily_sarima_df = pd.DataFrame(
    daily_sarima_results
)

# Restore overall SARIMA performance

sarima_metrics = evaluate_forecast(
    test,
    sarima_forecast
)

forecast_results["SARIMA"] = sarima_forecast

model_results.loc["SARIMA"] = sarima_metrics

# Restore forecast errors

sarima_test_errors = test - sarima_forecast

# Display recovered results

print("\nFORECAST VALIDATION")

print("Forecast observations:", len(sarima_forecast))
print("Forecast origins:", len(daily_sarima_df))
print("Missing predictions:", sarima_forecast.isna().sum())
print("Negative predictions:", (sarima_forecast < 0).sum())
print("Index aligned:", sarima_forecast.index.equals(test.index))

print("Minimum forecast:", round(sarima_forecast.min(), 6))
print("Maximum forecast:", round(sarima_forecast.max(), 6))

print("\nRECOVERED MODEL PERFORMANCE")

display(model_results.round(4))

print("\nDAILY SARIMA PERFORMANCE")

display(daily_sarima_df.round(4))

# Verify consistency with original results

expected_sarima_metrics = np.array([
    0.4308,
    0.6310,
    56.1436,
    39.0580
])

assert len(sarima_forecast) == 336
assert len(daily_sarima_df) == 14
assert sarima_forecast.isna().sum() == 0
assert sarima_forecast.index.equals(test.index)

assert np.allclose(
    model_results.loc["SARIMA"].to_numpy(),
    expected_sarima_metrics,
    atol=0.0001,
    rtol=0
)

print("\nOriginal SARIMA results successfully reproduced.")
print("All validation checks passed.")

# Save permanent backups

sarima_forecast.to_pickle(
    OUTPUT_DIR / "sarima_forecast.pkl"
)

forecast_results[["Actual", "SARIMA"]].to_csv(
    OUTPUT_DIR / "sarima_test_forecasts.csv"
)

daily_sarima_df.to_csv(
    OUTPUT_DIR / "sarima_daily_test_results.csv",
    index=False
)

model_results.to_csv(
    OUTPUT_DIR / "model_comparison.csv"
)

forecast_results.to_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results.to_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

sarima_test_errors.to_csv(
    OUTPUT_DIR / "sarima_test_errors.csv"
)

elapsed_minutes = (time.time() - start_time) / 60

print(f"\nExecution time: {elapsed_minutes:.2f} minutes")

print("SARIMA forecasts and results saved to Google Drive.")

print("\nSARIMA test forecast recovery completed successfully.")

# ===== Notebook cell 117 (zero-based) =====
# Restore SARIMAX configuration

sarimax_order = selected_order
sarimax_seasonal_order = selected_seasonal_order

WEEKLY_PERIOD = 168
FOURIER_K = 3

# Restore original exogenous feature function

def create_sarimax_exog(index):

    exog = pd.DataFrame(index=index)

    hour_of_week = index.dayofweek * 24 + index.hour

    exog["Weekend"] = (
        index.dayofweek >= 5
    ).astype(float)

    for k in range(1, FOURIER_K + 1):

        angle = (
            2 * np.pi * k * hour_of_week
            / WEEKLY_PERIOD
        )

        exog[f"Weekly_Sin_{k}"] = np.sin(angle)

        exog[f"Weekly_Cos_{k}"] = np.cos(angle)

    return exog.astype(float)


# Restore exogenous datasets

exog_train = create_sarimax_exog(
    train_clean.index
)

exog_test = create_sarimax_exog(
    test.index
)

exog_development = create_sarimax_exog(
    sarima_train.index
)

exog_validation = create_sarimax_exog(
    sarima_validation.index
)

exog_search = create_sarimax_exog(
    search_train.index
)

# Display recovery results

print("=" * 65)
print("SARIMAX EXOGENOUS VARIABLE RECOVERY")
print("=" * 65)

print("\nMODEL CONFIGURATION")

print("SARIMAX order:", sarimax_order)
print("Seasonal order:", sarimax_seasonal_order)
print("Weekly period:", WEEKLY_PERIOD)
print("Fourier harmonics:", FOURIER_K)

print("\nEXOGENOUS DATASET SHAPES")

print("Training:", exog_train.shape)
print("Development:", exog_development.shape)
print("Search:", exog_search.shape)
print("Validation:", exog_validation.shape)
print("Test:", exog_test.shape)

print("\nEXOGENOUS VARIABLES")

for column in exog_train.columns:
    print("-", column)

# Check matrix rank

exog_rank = np.linalg.matrix_rank(
    exog_train.to_numpy()
)

print("\nTraining exogenous matrix rank:", exog_rank)

# Validate all exogenous datasets

datasets = [
    ("Training", train_clean, exog_train),
    ("Development", sarima_train, exog_development),
    ("Search", search_train, exog_search),
    ("Validation", sarima_validation, exog_validation),
    ("Test", test, exog_test)
]

print("\nVALIDATION CHECKS")

for name, series, exog in datasets:

    assert series.index.equals(exog.index)
    assert len(series) == len(exog)
    assert exog.shape[1] == 7
    assert np.isfinite(exog.to_numpy()).all()
    assert exog.columns.equals(exog_train.columns)

    print(f"{name}: All checks passed.")

assert exog_rank == 7

assert exog_train.shape == (34230, 7)
assert exog_development.shape == (33894, 7)
assert exog_search.shape == (2160, 7)
assert exog_validation.shape == (336, 7)
assert exog_test.shape == (336, 7)

print("\nFirst five training observations:")

display(exog_train.head().round(4))

print("\nFirst five test observations:")

display(exog_test.head().round(4))

# Save permanent backups

exog_train.to_csv(
    OUTPUT_DIR / "sarimax_training_exog.csv"
)

exog_test.to_csv(
    OUTPUT_DIR / "sarimax_test_exog.csv"
)

exog_train.to_pickle(
    DATA_DIR / "exog_train.pkl"
)

exog_test.to_pickle(
    DATA_DIR / "exog_test.pkl"
)

exog_development.to_pickle(
    DATA_DIR / "exog_development.pkl"
)

exog_validation.to_pickle(
    DATA_DIR / "exog_validation.pkl"
)

exog_search.to_pickle(
    DATA_DIR / "exog_search.pkl"
)

print("\nAll validation checks passed.")

print("Exogenous datasets saved to Google Drive.")

print("\nSARIMAX exogenous variable recovery completed successfully.")

# ===== Notebook cell 119 (zero-based) =====
# Final SARIMAX model estimation

start_time = time.time()

print("=" * 65)
print("FINAL SARIMAX MODEL ESTIMATION")
print("=" * 65)

print("Non-seasonal order:", sarimax_order)
print("Seasonal order:", sarimax_seasonal_order)
print("Training observations:", len(train_clean))
print("Exogenous variables:", exog_train.shape[1])

# Validate training data

assert train_clean.index.equals(exog_train.index)
assert train_clean.isna().sum() == 0
assert np.isfinite(exog_train.to_numpy()).all()

# Specify final SARIMAX model

final_sarimax_model = SARIMAX(
    train_clean,
    exog=exog_train,
    order=sarimax_order,
    seasonal_order=sarimax_seasonal_order,
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

print("\nFitting final SARIMAX model...", flush=True)

# Estimate model parameters

with warnings.catch_warnings(record=True) as fit_warnings:

    warnings.simplefilter("always")

    final_sarimax_fit = final_sarimax_model.fit(
        disp=False,
        maxiter=150,
        low_memory=True
    )

# Check model convergence

final_sarimax_converged = (
    final_sarimax_fit.mle_retvals.get(
        "converged", False
    )
)

elapsed_minutes = (time.time() - start_time) / 60

print("\nMODEL ESTIMATION RESULTS")

print("Converged:", final_sarimax_converged)
print("AIC:", round(final_sarimax_fit.aic, 4))
print("BIC:", round(final_sarimax_fit.bic, 4))
print("Log-likelihood:", round(final_sarimax_fit.llf, 4))
print("Number of parameters:", len(final_sarimax_fit.params))

print(f"Estimation time: {elapsed_minutes:.2f} minutes")

# Display full statistical model summary

print("\nFINAL SARIMAX MODEL SUMMARY")

print(final_sarimax_fit.summary())

# Extract model coefficients

final_sarimax_coefficients = pd.DataFrame({
    "Coefficient": final_sarimax_fit.params,
    "Standard_Error": final_sarimax_fit.bse,
    "P_Value": final_sarimax_fit.pvalues
})

final_sarimax_coefficients["Significant_5%"] = (
    final_sarimax_coefficients["P_Value"] < 0.05
)

print("\nMODEL COEFFICIENTS")

display(final_sarimax_coefficients.round(6))

# Extract exogenous variable coefficients

final_sarimax_exog_coefficients = (
    final_sarimax_coefficients.loc[
        exog_train.columns
    ].copy()
)

print("\nEXOGENOUS VARIABLE COEFFICIENTS")

display(final_sarimax_exog_coefficients.round(6))

print(
    "\nSignificant exogenous variables at 5%:",
    final_sarimax_exog_coefficients[
        "Significant_5%"
    ].sum(),
    "out of",
    exog_train.shape[1]
)

# Compare final SARIMA and SARIMAX models

statistical_model_comparison = pd.DataFrame({
    "SARIMA": {
        "Parameters": len(final_sarima_fit.params),
        "AIC": final_sarima_fit.aic,
        "BIC": final_sarima_fit.bic,
        "Log_Likelihood": final_sarima_fit.llf
    },
    "SARIMAX": {
        "Parameters": len(final_sarimax_fit.params),
        "AIC": final_sarimax_fit.aic,
        "BIC": final_sarimax_fit.bic,
        "Log_Likelihood": final_sarimax_fit.llf
    }
}).T

print("\nSARIMA AND SARIMAX MODEL COMPARISON")

display(statistical_model_comparison.round(4))

print(
    "\nAIC difference (SARIMAX - SARIMA):",
    round(
        final_sarimax_fit.aic - final_sarima_fit.aic,
        4
    )
)

print(
    "BIC difference (SARIMAX - SARIMA):",
    round(
        final_sarimax_fit.bic - final_sarima_fit.bic,
        4
    )
)

# Extract residuals after initial burn-in period

burn_in = max(
    final_sarimax_fit.loglikelihood_burn,
    48
)

final_sarimax_residuals = (
    final_sarimax_fit.resid.iloc[burn_in:].copy()
)

print("\nRESIDUAL SUMMARY")

print("Residual observations:", len(final_sarimax_residuals))

print(
    "Residual mean:",
    round(final_sarimax_residuals.mean(), 6)
)

print(
    "Residual standard deviation:",
    round(final_sarimax_residuals.std(), 6)
)

print(
    "Missing residuals:",
    final_sarimax_residuals.isna().sum()
)

# Display estimation warnings

print("\nESTIMATION WARNINGS")

if fit_warnings:

    for warning in fit_warnings:
        print("-", str(warning.message))

else:

    print("No warnings.")

# Validate final model

assert final_sarimax_converged, "Model did not converge."

assert np.isfinite(final_sarimax_fit.params).all()
assert np.isfinite(final_sarimax_residuals).all()
assert len(final_sarimax_fit.params) == 13
assert len(final_sarimax_residuals) == 34182

print("\nAll validation checks passed.")

# Save estimation results to Google Drive

final_sarimax_coefficients.to_csv(
    OUTPUT_DIR / "final_sarimax_coefficients.csv"
)

final_sarimax_exog_coefficients.to_csv(
    OUTPUT_DIR / "final_sarimax_exog_coefficients.csv"
)

statistical_model_comparison.to_csv(
    OUTPUT_DIR / "statistical_model_comparison.csv"
)

with open(
    OUTPUT_DIR / "final_sarimax_summary.txt",
    "w"
) as f:

    f.write(final_sarimax_fit.summary().as_text())

# Save fitted SARIMAX model permanently

MODEL_DIR.mkdir(parents=True, exist_ok=True)

final_sarimax_fit.save(
    str(MODEL_DIR / "final_sarimax_fit.pkl")
)

final_sarimax_fit.params.to_csv(
    MODEL_DIR / "final_sarimax_parameters.csv"
)

final_sarimax_residuals.to_pickle(
    OUTPUT_DIR / "final_sarimax_residuals.pkl"
)

print("\nFitted SARIMAX model saved to Google Drive.")

print("\nFinal SARIMAX model estimation completed.")

# ===== Notebook cell 122 (zero-based) =====
# SARIMAX residual diagnostics

from scipy import stats
from statsmodels.tsa.stattools import acf
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera

print("=" * 65)
print("SARIMAX RESIDUAL DIAGNOSTICS")
print("=" * 65)

# Prepare residual series

sarimax_residuals = final_sarimax_residuals.copy()

assert len(sarimax_residuals) == 34182
assert np.isfinite(sarimax_residuals).all()

# Jarque-Bera normality test

jb_stat, jb_pvalue, jb_skew, jb_kurtosis = (
    jarque_bera(sarimax_residuals)
)

# Calculate descriptive residual statistics

sarimax_residual_summary = pd.DataFrame({
    "Statistic": [
        "Observations",
        "Mean",
        "Standard deviation",
        "Median",
        "Minimum",
        "Maximum",
        "Skewness",
        "Excess kurtosis",
        "Jarque-Bera statistic",
        "Jarque-Bera p-value"
    ],
    "Value": [
        len(sarimax_residuals),
        sarimax_residuals.mean(),
        sarimax_residuals.std(),
        sarimax_residuals.median(),
        sarimax_residuals.min(),
        sarimax_residuals.max(),
        jb_skew,
        jb_kurtosis - 3,
        jb_stat,
        jb_pvalue
    ]
})

print("\nRESIDUAL DESCRIPTIVE STATISTICS")

display(sarimax_residual_summary.round(6))

# Ljung-Box tests
# Adjust degrees of freedom for five ARMA terms

diagnostic_lags = [12, 24, 48, 168]

sarimax_ljung_box_results = acorr_ljungbox(
    sarimax_residuals,
    lags=diagnostic_lags,
    model_df=5,
    return_df=True
)

sarimax_ljung_box_results["Reject_H0_5%"] = (
    sarimax_ljung_box_results["lb_pvalue"] < 0.05
)

sarimax_ljung_box_results.index.name = "Lag"

print("\nLJUNG-BOX AUTOCORRELATION TESTS")

display(sarimax_ljung_box_results)

# Calculate residual autocorrelation

sarimax_acf_values = acf(
    sarimax_residuals,
    nlags=336,
    fft=True
)

selected_lags = [1, 2, 12, 24, 48, 72, 168, 336]

confidence_limit = (
    1.96 / np.sqrt(len(sarimax_residuals))
)

sarimax_residual_acf = pd.DataFrame({
    "Lag": selected_lags,
    "ACF": [
        sarimax_acf_values[lag]
        for lag in selected_lags
    ]
})

sarimax_residual_acf["Outside_95%_Bounds"] = (
    sarimax_residual_acf["ACF"].abs()
    > confidence_limit
)

print("\nSELECTED RESIDUAL AUTOCORRELATIONS")

display(sarimax_residual_acf.round(6))

print(
    "Approximate 95% confidence bounds:",
    f"+/- {confidence_limit:.6f}"
)

# Compare SARIMA and SARIMAX residuals

sarima_acf_values = acf(
    final_sarima_residuals,
    nlags=336,
    fft=True
)

residual_model_comparison = pd.DataFrame({
    "SARIMA": {
        "Residual mean":
            final_sarima_residuals.mean(),
        "Residual standard deviation":
            final_sarima_residuals.std(),
        "Lag 1 ACF":
            sarima_acf_values[1],
        "Lag 24 ACF":
            sarima_acf_values[24],
        "Lag 168 ACF":
            sarima_acf_values[168],
        "Lag 336 ACF":
            sarima_acf_values[336]
    },
    "SARIMAX": {
        "Residual mean":
            sarimax_residuals.mean(),
        "Residual standard deviation":
            sarimax_residuals.std(),
        "Lag 1 ACF":
            sarimax_acf_values[1],
        "Lag 24 ACF":
            sarimax_acf_values[24],
        "Lag 168 ACF":
            sarimax_acf_values[168],
        "Lag 336 ACF":
            sarimax_acf_values[336]
    }
})

print("\nSARIMA VS SARIMAX RESIDUAL COMPARISON")

display(residual_model_comparison.round(6))

# Create residual diagnostic plots

fig, axes = plt.subplots(
    3, 2,
    figsize=(18, 15)
)

# Plot 1: Residual time series

axes[0, 0].plot(
    sarimax_residuals.index,
    sarimax_residuals,
    linewidth=0.5,
    color="steelblue"
)

axes[0, 0].axhline(
    0,
    color="red",
    linestyle="--"
)

axes[0, 0].set_title(
    "SARIMAX Residuals Over Time"
)

axes[0, 0].set_xlabel("Date")
axes[0, 0].set_ylabel("Residual (kW)")

# Plot 2: Residual distribution

sns.histplot(
    sarimax_residuals,
    bins=70,
    kde=True,
    ax=axes[0, 1],
    color="steelblue"
)

axes[0, 1].axvline(
    0,
    color="red",
    linestyle="--"
)

axes[0, 1].set_title(
    "SARIMAX Residual Distribution"
)

axes[0, 1].set_xlabel("Residual (kW)")

# Plot 3: Short-term residual autocorrelation

plot_acf(
    sarimax_residuals,
    lags=48,
    zero=False,
    alpha=0.05,
    ax=axes[1, 0]
)

axes[1, 0].set_title(
    "Residual ACF — Short-Term and Daily Lags"
)

axes[1, 0].set_xlabel("Lag (hours)")

# Plot 4: Extended residual autocorrelation

plot_acf(
    sarimax_residuals,
    lags=336,
    zero=False,
    alpha=0.05,
    ax=axes[1, 1]
)

axes[1, 1].axvline(
    168,
    color="red",
    linestyle="--",
    alpha=0.7,
    label="Weekly lag"
)

axes[1, 1].set_title(
    "Residual ACF — Extended Weekly Lags"
)

axes[1, 1].set_xlabel("Lag (hours)")
axes[1, 1].legend()

# Plot 5: Normal Q-Q plot

stats.probplot(
    sarimax_residuals,
    dist="norm",
    plot=axes[2, 0]
)

axes[2, 0].set_title(
    "SARIMAX Residual Normal Q-Q Plot"
)

# Plot 6: Rolling residual standard deviation

rolling_residual_std = (
    sarimax_residuals
    .rolling(window=168)
    .std()
)

axes[2, 1].plot(
    rolling_residual_std.index,
    rolling_residual_std,
    color="darkorange",
    linewidth=0.8
)

axes[2, 1].axhline(
    sarimax_residuals.std(),
    color="red",
    linestyle="--",
    label="Overall standard deviation"
)

axes[2, 1].set_title(
    "Rolling Residual Standard Deviation (168 Hours)"
)

axes[2, 1].set_xlabel("Date")
axes[2, 1].set_ylabel("Standard deviation (kW)")
axes[2, 1].legend()

fig.suptitle(
    "Final SARIMAX Model — Residual Diagnostics",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

# Save diagnostic figure

fig.savefig(
    FIGURE_DIR / "sarimax_residual_diagnostics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save diagnostic results permanently

sarimax_residual_summary.to_csv(
    OUTPUT_DIR / "sarimax_residual_summary.csv",
    index=False
)

sarimax_ljung_box_results.to_csv(
    OUTPUT_DIR / "sarimax_ljung_box_results.csv"
)

sarimax_residual_acf.to_csv(
    OUTPUT_DIR / "sarimax_residual_acf.csv",
    index=False
)

residual_model_comparison.to_csv(
    OUTPUT_DIR / "residual_model_comparison.csv"
)

print("\nDiagnostic figures and results saved to Google Drive.")

print("\nSARIMAX residual diagnostics completed successfully.")

# ===== Notebook cell 125 (zero-based) =====
# SARIMAX rolling-origin test forecasting

start_time = time.time()

print("=" * 65)
print("SARIMAX ROLLING-ORIGIN TEST FORECASTING")
print("=" * 65)

# Validate model and test configuration

assert final_sarimax_converged
assert train_clean.index.equals(exog_train.index)
assert test.index.equals(exog_test.index)
assert exog_train.columns.equals(exog_test.columns)
assert len(test) == 336
assert FORECAST_HORIZON == 24
assert test.isna().sum() == 0
assert np.isfinite(exog_test.to_numpy()).all()

print("Model order:", sarimax_order)
print("Seasonal order:", sarimax_seasonal_order)
print("Forecast horizon:", FORECAST_HORIZON)
print("Test observations:", len(test))
print("Test start:", test.index.min())
print("Test end:", test.index.max())

# Restore full filtering results using fitted parameters
# No parameter re-estimation is performed

print("\nInitialising SARIMAX model state...", flush=True)

sarimax_state = final_sarimax_model.filter(
    final_sarimax_fit.params,
    low_memory=False
)

# Initialise forecast storage

sarimax_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="SARIMAX"
)

daily_sarimax_results = []

# Rolling-origin forecasting

print("\nGenerating daily forecasts...\n")

for start in range(
    0, len(test), FORECAST_HORIZON
):

    # Identify the next 24-hour forecast block

    actual_block = test.iloc[
        start:start + FORECAST_HORIZON
    ]

    exog_block = exog_test.loc[
        actual_block.index
    ]

    # Generate forecasts before observing actual demand

    predictions = sarimax_state.forecast(
        steps=len(actual_block),
        exog=exog_block
    )

    # Validate forecast block

    assert predictions.index.equals(
        actual_block.index
    )

    assert np.isfinite(predictions).all()

    # Store hourly predictions

    sarimax_forecast.loc[
        actual_block.index
    ] = predictions.to_numpy()

    # Calculate daily evaluation metrics

    daily_metrics = evaluate_forecast(
        actual_block,
        predictions
    )

    daily_sarimax_results.append({
        "Date": actual_block.index[0].date(),
        **daily_metrics
    })

    origin_number = (
        start // FORECAST_HORIZON
    ) + 1

    print(
        f"Origin {origin_number:02d}/14 | "
        f"{actual_block.index[0].date()} | "
        f"RMSE: {daily_metrics['RMSE']:.4f}"
    )

    # Update model state only after forecasting
    # Estimated parameters remain fixed

    if start + FORECAST_HORIZON < len(test):

        sarimax_state = sarimax_state.extend(
            actual_block,
            exog=exog_block
        )

# Convert daily results into a DataFrame

daily_sarimax_df = pd.DataFrame(
    daily_sarimax_results
)

# Calculate overall forecasting performance

sarimax_metrics = evaluate_forecast(
    test,
    sarimax_forecast
)

# Update combined forecasting results

forecast_results["SARIMAX"] = sarimax_forecast

model_results.loc["SARIMAX"] = sarimax_metrics

# Calculate forecast errors

sarimax_test_errors = test - sarimax_forecast

# Validate completed forecasts

print("\nFORECAST VALIDATION")

print("Forecast observations:", len(sarimax_forecast))
print("Forecast origins:", len(daily_sarimax_df))

print(
    "Missing predictions:",
    sarimax_forecast.isna().sum()
)

print(
    "Negative predictions:",
    (sarimax_forecast < 0).sum()
)

print(
    "Index aligned:",
    sarimax_forecast.index.equals(test.index)
)

print(
    "Minimum forecast:",
    round(sarimax_forecast.min(), 6)
)

print(
    "Maximum forecast:",
    round(sarimax_forecast.max(), 6)
)

assert len(sarimax_forecast) == 336
assert len(daily_sarimax_df) == 14
assert sarimax_forecast.isna().sum() == 0
assert sarimax_forecast.index.equals(test.index)
assert np.isfinite(sarimax_forecast).all()

# Display overall model performance

print("\nOVERALL MODEL PERFORMANCE")

display(model_results.round(4))

# Display daily SARIMAX performance

print("\nDAILY SARIMAX PERFORMANCE")

display(daily_sarimax_df.round(4))

# Compare SARIMAX directly with SARIMA

sarimax_vs_sarima = pd.DataFrame({
    "SARIMA": model_results.loc["SARIMA"],
    "SARIMAX": model_results.loc["SARIMAX"]
})

sarimax_vs_sarima["Improvement (%)"] = (
    (
        sarimax_vs_sarima["SARIMA"]
        - sarimax_vs_sarima["SARIMAX"]
    )
    / sarimax_vs_sarima["SARIMA"]
    * 100
)

print("\nSARIMAX VS SARIMA PERFORMANCE")

display(sarimax_vs_sarima.round(4))

# Identify the best model for each metric

print("\nBEST MODEL BY EVALUATION METRIC")

for metric in model_results.columns:

    best_model = model_results[metric].idxmin()

    best_value = model_results.loc[
        best_model, metric
    ]

    print(
        f"{metric}: {best_model} "
        f"({best_value:.4f})"
    )

# Save forecasting results to Google Drive

sarimax_forecast.to_pickle(
    OUTPUT_DIR / "sarimax_forecast.pkl"
)

forecast_results[["Actual", "SARIMAX"]].to_csv(
    OUTPUT_DIR / "sarimax_test_forecasts.csv"
)

daily_sarimax_df.to_csv(
    OUTPUT_DIR / "sarimax_daily_test_results.csv",
    index=False
)

sarimax_vs_sarima.to_csv(
    OUTPUT_DIR / "sarimax_vs_sarima.csv"
)

sarimax_test_errors.to_csv(
    OUTPUT_DIR / "sarimax_test_errors.csv"
)

model_results.to_csv(
    OUTPUT_DIR / "model_comparison.csv"
)

forecast_results.to_csv(
    OUTPUT_DIR / "all_model_forecasts.csv"
)

forecast_results.to_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results.to_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

# Report execution time

elapsed_minutes = (
    time.time() - start_time
) / 60

print("\nAll validation checks passed.")

print(
    f"Execution time: "
    f"{elapsed_minutes:.2f} minutes"
)

print("Forecasts and results saved to Google Drive.")

print("\nSARIMAX test forecasting completed successfully.")

# ===== Notebook cell 128 (zero-based) =====
# SARIMAX forecast visualisation and comparative analysis

print("=" * 65)
print("SARIMAX FORECAST VISUALISATION AND COMPARATIVE ANALYSIS")
print("=" * 65)

# Validate forecast availability

assert len(test) == 336
assert sarimax_forecast.index.equals(test.index)
assert sarima_forecast.index.equals(test.index)
assert np.isfinite(sarimax_forecast).all()
assert np.isfinite(sarima_forecast).all()

# Calculate forecast errors

sarimax_test_errors = test - sarimax_forecast
sarima_test_errors = test - sarima_forecast

# Select first seven days for detailed visualisation

first_week = test.index[:168]

# Prepare model performance comparison

comparison_models = [
    "Naive",
    "Seasonal_Naive",
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX"
]

comparison_results = model_results.loc[
    comparison_models
].copy()

# Create forecast visualisations

fig, axes = plt.subplots(
    3, 2,
    figsize=(20, 16)
)

# Plot 1: Full test period

axes[0, 0].plot(
    test.index,
    test,
    label="Actual",
    color="black",
    linewidth=1.2
)

axes[0, 0].plot(
    sarima_forecast.index,
    sarima_forecast,
    label="SARIMA",
    color="forestgreen",
    linewidth=1.1,
    alpha=0.8
)

axes[0, 0].plot(
    sarimax_forecast.index,
    sarimax_forecast,
    label="SARIMAX",
    color="steelblue",
    linewidth=1.1,
    alpha=0.8
)

axes[0, 0].set_title(
    "Actual vs Predicted Demand — Full Test Period"
)

axes[0, 0].set_xlabel("Date")
axes[0, 0].set_ylabel("Electricity demand (kW)")
axes[0, 0].legend()
axes[0, 0].tick_params(axis="x", rotation=30)

# Plot 2: First seven days

axes[0, 1].plot(
    first_week,
    test.loc[first_week],
    label="Actual",
    color="black",
    linewidth=1.3
)

axes[0, 1].plot(
    first_week,
    sarima_forecast.loc[first_week],
    label="SARIMA",
    color="forestgreen",
    linewidth=1.2
)

axes[0, 1].plot(
    first_week,
    sarimax_forecast.loc[first_week],
    label="SARIMAX",
    color="steelblue",
    linewidth=1.2
)

axes[0, 1].set_title(
    "Detailed Forecast Comparison — First Seven Days"
)

axes[0, 1].set_xlabel("Date")
axes[0, 1].set_ylabel("Electricity demand (kW)")
axes[0, 1].legend()
axes[0, 1].tick_params(axis="x", rotation=30)

# Plot 3: SARIMAX forecast errors

axes[1, 0].plot(
    sarimax_test_errors.index,
    sarimax_test_errors,
    color="steelblue",
    linewidth=1
)

axes[1, 0].axhline(
    0,
    color="red",
    linestyle="--",
    label="Zero error"
)

axes[1, 0].set_title(
    "SARIMAX Forecast Errors Over Time"
)

axes[1, 0].set_xlabel("Date")
axes[1, 0].set_ylabel("Actual - Predicted (kW)")
axes[1, 0].legend()
axes[1, 0].tick_params(axis="x", rotation=30)

# Plot 4: Actual versus predicted scatter plot

axes[1, 1].scatter(
    test,
    sarima_forecast,
    alpha=0.45,
    color="forestgreen",
    label="SARIMA",
    s=25
)

axes[1, 1].scatter(
    test,
    sarimax_forecast,
    alpha=0.45,
    color="steelblue",
    label="SARIMAX",
    s=25
)

lower_limit = min(
    test.min(),
    sarima_forecast.min(),
    sarimax_forecast.min()
)

upper_limit = max(
    test.max(),
    sarima_forecast.max(),
    sarimax_forecast.max()
)

axes[1, 1].plot(
    [lower_limit, upper_limit],
    [lower_limit, upper_limit],
    color="red",
    linestyle="--",
    label="Perfect prediction"
)

axes[1, 1].set_xlim(lower_limit, upper_limit)
axes[1, 1].set_ylim(lower_limit, upper_limit)
axes[1, 1].set_aspect("equal", adjustable="box")

axes[1, 1].set_title(
    "Actual vs Predicted Electricity Demand"
)

axes[1, 1].set_xlabel("Actual demand (kW)")
axes[1, 1].set_ylabel("Predicted demand (kW)")
axes[1, 1].legend()

# Plot 5: Daily RMSE comparison

daily_dates = pd.to_datetime(
    daily_sarimax_df["Date"]
)

assert np.array_equal(
    pd.to_datetime(daily_sarima_df["Date"]).to_numpy(),
    daily_dates.to_numpy()
)

axes[2, 0].plot(
    daily_dates,
    daily_sarima_df["RMSE"],
    marker="o",
    color="forestgreen",
    label="SARIMA"
)

axes[2, 0].plot(
    daily_dates,
    daily_sarimax_df["RMSE"],
    marker="s",
    color="steelblue",
    label="SARIMAX"
)

axes[2, 0].set_title(
    "Daily RMSE — SARIMA vs SARIMAX"
)

axes[2, 0].set_xlabel("Forecast date")
axes[2, 0].set_ylabel("RMSE (kW)")
axes[2, 0].legend()
axes[2, 0].tick_params(axis="x", rotation=30)

# Plot 6: Overall MAE and RMSE comparison

x = np.arange(len(comparison_models))
width = 0.35

mae_bars = axes[2, 1].bar(
    x - width / 2,
    comparison_results["MAE"],
    width,
    label="MAE",
    color="steelblue"
)

rmse_bars = axes[2, 1].bar(
    x + width / 2,
    comparison_results["RMSE"],
    width,
    label="RMSE",
    color="darkorange"
)

axes[2, 1].bar_label(
    mae_bars,
    fmt="%.3f",
    padding=3,
    fontsize=9
)

axes[2, 1].bar_label(
    rmse_bars,
    fmt="%.3f",
    padding=3,
    fontsize=9
)

axes[2, 1].set_xticks(x)

axes[2, 1].set_xticklabels(
    [
        "Naive",
        "Seasonal\nNaive",
        "Weekly\nNaive",
        "SARIMA",
        "SARIMAX"
    ]
)

axes[2, 1].set_ylim(
    0,
    comparison_results["RMSE"].max() * 1.18
)

axes[2, 1].set_title(
    "Overall Forecasting Performance"
)

axes[2, 1].set_ylabel("Forecast error (kW)")
axes[2, 1].legend()

fig.suptitle(
    "SARIMAX Forecast Evaluation and Model Comparison",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

fig.savefig(
    FIGURE_DIR / "sarimax_forecast_visualisation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Forecast error descriptive statistics

forecast_error_summary = pd.DataFrame({
    "SARIMA": {
        "Mean error": sarima_test_errors.mean(),
        "Error standard deviation": sarima_test_errors.std(),
        "Maximum absolute error": sarima_test_errors.abs().max(),
        "Maximum forecast": sarima_forecast.max(),
        "Minimum forecast": sarima_forecast.min()
    },
    "SARIMAX": {
        "Mean error": sarimax_test_errors.mean(),
        "Error standard deviation": sarimax_test_errors.std(),
        "Maximum absolute error": sarimax_test_errors.abs().max(),
        "Maximum forecast": sarimax_forecast.max(),
        "Minimum forecast": sarimax_forecast.min()
    }
})

print("\nFORECAST ERROR SUMMARY")

display(forecast_error_summary.round(4))

# Calculate improvement relative to benchmark models

sarimax_benchmark_improvement = (
    (
        comparison_results.loc[comparison_models[:3]]
        - comparison_results.loc["SARIMAX"]
    )
    / comparison_results.loc[comparison_models[:3]]
    * 100
)

print("\nSARIMAX IMPROVEMENT OVER BENCHMARKS (%)")

display(sarimax_benchmark_improvement.round(2))

# Peak-demand analysis
# Define peak observations using the training 90th percentile

peak_threshold = train_clean.quantile(0.90)

peak_mask = test >= peak_threshold

assert peak_mask.sum() > 0

peak_demand_comparison = pd.DataFrame({
    "Actual": test.loc[peak_mask],
    "SARIMA": sarima_forecast.loc[peak_mask],
    "SARIMAX": sarimax_forecast.loc[peak_mask]
})

peak_performance = pd.DataFrame({
    "SARIMA": evaluate_forecast(
        peak_demand_comparison["Actual"],
        peak_demand_comparison["SARIMA"]
    ),
    "SARIMAX": evaluate_forecast(
        peak_demand_comparison["Actual"],
        peak_demand_comparison["SARIMAX"]
    )
}).T

print("\nPEAK-DEMAND FORECASTING ANALYSIS")

print("Training-based peak threshold:",
      round(peak_threshold, 4), "kW")

print("Peak-demand test observations:",
      int(peak_mask.sum()))

print("Maximum actual demand:",
      round(test.max(), 4), "kW")

print("Mean actual peak demand:",
      round(test.loc[peak_mask].mean(), 4), "kW")

print("Mean SARIMA prediction during peaks:",
      round(sarima_forecast.loc[peak_mask].mean(), 4), "kW")

print("Mean SARIMAX prediction during peaks:",
      round(sarimax_forecast.loc[peak_mask].mean(), 4), "kW")

display(peak_performance.round(4))

# Examine the hour of maximum actual demand

maximum_demand_time = test.idxmax()

print("\nMAXIMUM ACTUAL DEMAND EVENT")

print("Timestamp:", maximum_demand_time)

print("Actual:",
      round(test.loc[maximum_demand_time], 4), "kW")

print("SARIMA:",
      round(sarima_forecast.loc[maximum_demand_time], 4), "kW")

print("SARIMAX:",
      round(sarimax_forecast.loc[maximum_demand_time], 4), "kW")

# Investigate highest daily MAPE

worst_mape_row = daily_sarimax_df.loc[
    daily_sarimax_df["MAPE (%)"].idxmax()
]

worst_mape_date = pd.Timestamp(
    worst_mape_row["Date"]
)

worst_day_mask = (
    test.index.normalize() == worst_mape_date
)

worst_day_analysis = pd.DataFrame({
    "Actual": test.loc[worst_day_mask],
    "SARIMA": sarima_forecast.loc[worst_day_mask],
    "SARIMAX": sarimax_forecast.loc[worst_day_mask]
})

worst_day_analysis["SARIMAX_Absolute_Error"] = (
    worst_day_analysis["Actual"]
    - worst_day_analysis["SARIMAX"]
).abs()

worst_day_analysis["SARIMAX_APE (%)"] = (
    worst_day_analysis["SARIMAX_Absolute_Error"]
    / worst_day_analysis["Actual"].abs().replace(0, np.nan)
    * 100
)

print("\nHIGHEST DAILY MAPE INVESTIGATION")

print("Date:", worst_mape_date.date())

print("Daily MAPE:",
      round(worst_mape_row["MAPE (%)"], 4), "%")

print("Minimum actual demand:",
      round(worst_day_analysis["Actual"].min(), 4), "kW")

print("Mean actual demand:",
      round(worst_day_analysis["Actual"].mean(), 4), "kW")

print("Mean SARIMAX forecast:",
      round(worst_day_analysis["SARIMAX"].mean(), 4), "kW")

print("\nFive largest hourly percentage errors:")

display(
    worst_day_analysis.sort_values(
        "SARIMAX_APE (%)",
        ascending=False
    ).head(5).round(4)
)

# Daily RMSE comparison

daily_rmse_comparison = pd.DataFrame({
    "Date": daily_dates,
    "SARIMA_RMSE": daily_sarima_df["RMSE"].to_numpy(),
    "SARIMAX_RMSE": daily_sarimax_df["RMSE"].to_numpy()
})

daily_rmse_comparison["Better_Model"] = np.select(
    [
        daily_rmse_comparison["SARIMAX_RMSE"]
        < daily_rmse_comparison["SARIMA_RMSE"],

        daily_rmse_comparison["SARIMA_RMSE"]
        < daily_rmse_comparison["SARIMAX_RMSE"]
    ],
    ["SARIMAX", "SARIMA"],
    default="Tie"
)

print("\nDAILY RMSE MODEL COMPARISON")

display(daily_rmse_comparison.round(4))

print("\nNumber of days each model performed better:")

display(
    daily_rmse_comparison["Better_Model"].value_counts()
)

# Save analysis results permanently

forecast_error_summary.to_csv(
    OUTPUT_DIR / "statistical_forecast_error_summary.csv"
)

sarimax_benchmark_improvement.to_csv(
    OUTPUT_DIR / "sarimax_benchmark_improvement.csv"
)

peak_demand_comparison.to_csv(
    OUTPUT_DIR / "peak_demand_forecasts.csv"
)

peak_performance.to_csv(
    OUTPUT_DIR / "peak_demand_performance.csv"
)

worst_day_analysis.to_csv(
    OUTPUT_DIR / "sarimax_highest_mape_day.csv"
)

daily_rmse_comparison.to_csv(
    OUTPUT_DIR / "statistical_daily_rmse_comparison.csv",
    index=False
)

print("\nFigures and analysis results saved to Google Drive.")

print("\nSARIMAX forecast visualisation completed successfully.")

# ===== Notebook cell 131 (zero-based) =====
# Additional benchmark forecasting models: Mean and Drift

start_time = time.time()

print("=" * 65)
print("ADDITIONAL BENCHMARK FORECASTING MODELS")
print("=" * 65)

# Validate existing datasets

assert len(train_clean) == 34230
assert len(test) == 336
assert FORECAST_HORIZON == 24
assert train_clean.isna().sum() == 0
assert test.isna().sum() == 0
assert train_clean.index.max() < test.index.min()

# Initialise forecast series

mean_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="Mean"
)

drift_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="Drift"
)

daily_mean_results = []
daily_drift_results = []

# Generate rolling-origin forecasts

for start in range(0, len(test), FORECAST_HORIZON):

    actual_block = test.iloc[
        start:start + FORECAST_HORIZON
    ]

    # Only observations available at the forecast origin

    history = pd.concat([
        train_clean,
        test.iloc[:start]
    ])

    assert history.index.max() < actual_block.index.min()

    # Mean forecast

    mean_predictions = np.repeat(
        history.mean(),
        len(actual_block)
    )

    # Drift forecast

    historical_drift = (
        history.iloc[-1] - history.iloc[0]
    ) / (len(history) - 1)

    forecast_steps = np.arange(
        1,
        len(actual_block) + 1
    )

    drift_predictions = (
        history.iloc[-1]
        + forecast_steps * historical_drift
    )

    # Validate predictions

    assert np.isfinite(mean_predictions).all()
    assert np.isfinite(drift_predictions).all()

    # Store predictions

    mean_forecast.loc[actual_block.index] = (
        mean_predictions
    )

    drift_forecast.loc[actual_block.index] = (
        drift_predictions
    )

    # Daily evaluation

    daily_mean_results.append({
        "Date": actual_block.index[0].date(),
        **evaluate_forecast(
            actual_block,
            mean_predictions
        )
    })

    daily_drift_results.append({
        "Date": actual_block.index[0].date(),
        **evaluate_forecast(
            actual_block,
            drift_predictions
        )
    })

# Overall evaluation

mean_metrics = evaluate_forecast(
    test,
    mean_forecast
)

drift_metrics = evaluate_forecast(
    test,
    drift_forecast
)

# Update existing forecast and performance tables

forecast_results["Mean"] = mean_forecast
forecast_results["Drift"] = drift_forecast

model_results.loc["Mean"] = mean_metrics
model_results.loc["Drift"] = drift_metrics

# Complete benchmark comparison

benchmark_names = [
    "Mean",
    "Naive",
    "Seasonal_Naive",
    "Weekly_Naive",
    "Drift"
]

benchmark_results = model_results.loc[
    benchmark_names
].copy()

benchmark_ranked = benchmark_results.sort_values(
    "RMSE"
)

# Daily results

daily_mean_df = pd.DataFrame(daily_mean_results)
daily_drift_df = pd.DataFrame(daily_drift_results)

# Final validation

for name in ["Mean", "Drift"]:

    predictions = forecast_results[name]

    assert len(predictions) == 336
    assert predictions.index.equals(test.index)
    assert predictions.isna().sum() == 0
    assert np.isfinite(predictions).all()

assert len(daily_mean_df) == 14
assert len(daily_drift_df) == 14

print("\nFORECAST VALIDATION")

print("Forecast horizon:", FORECAST_HORIZON)
print("Test observations:", len(test))
print("Forecast origins:", len(daily_mean_df))

for name in ["Mean", "Drift"]:

    predictions = forecast_results[name]

    print(f"\n{name} forecast:")

    print("Missing predictions:",
          predictions.isna().sum())

    print("Negative predictions:",
          int((predictions < 0).sum()))

    print("Minimum forecast:",
          round(predictions.min(), 6))

    print("Maximum forecast:",
          round(predictions.max(), 6))

    print("Index aligned:",
          predictions.index.equals(test.index))

# Display complete benchmark results

print("\nCOMPLETE BENCHMARK PERFORMANCE")

display(benchmark_results.round(4))

print("\nBENCHMARK RANKING BY RMSE")

display(benchmark_ranked.round(4))

# Identify strongest benchmark for each metric

print("\nBEST BENCHMARK BY EVALUATION METRIC")

for metric in benchmark_results.columns:

    best_model = benchmark_results[metric].idxmin()
    best_value = benchmark_results[metric].min()

    print(f"{metric}: {best_model} ({best_value:.4f})")

strongest_benchmark = benchmark_ranked.index[0]

print("\nStrongest benchmark by RMSE:",
      strongest_benchmark)

# Display updated overall model comparison

print("\nUPDATED OVERALL MODEL PERFORMANCE")

display(
    model_results.sort_values("RMSE").round(4)
)

# Save results to Google Drive

benchmark_results.to_csv(
    OUTPUT_DIR / "benchmark_results.csv"
)

benchmark_ranked.to_csv(
    OUTPUT_DIR / "benchmark_ranked_results.csv"
)

forecast_results[
    ["Actual"] + benchmark_names
].to_csv(
    OUTPUT_DIR / "benchmark_forecasts.csv"
)

daily_mean_df.to_csv(
    OUTPUT_DIR / "mean_daily_test_results.csv",
    index=False
)

daily_drift_df.to_csv(
    OUTPUT_DIR / "drift_daily_test_results.csv",
    index=False
)

model_results.to_csv(
    OUTPUT_DIR / "model_comparison.csv"
)

forecast_results.to_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results.to_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

print("\nAll validation checks passed.")

print(
    "Execution time:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("Results saved to Google Drive.")

print("\nAdditional benchmark forecasting completed successfully.")

# ===== Notebook cell 134 (zero-based) =====
# Expanded SARIMA parameter search configuration

from itertools import product
from pathlib import Path
import hashlib
import json
import time
import warnings

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

print("=" * 65)
print("EXPANDED SARIMA PARAMETER SEARCH CONFIGURATION")
print("=" * 65)

# Define compulsory non-seasonal parameter ranges

P_VALUES_NS = list(range(0, 7))
D_VALUES_NS = list(range(0, 3))
Q_VALUES_NS = list(range(0, 7))

# Define seasonal parameter ranges

P_VALUES_S = [0, 1]
D_VALUES_S = [0, 1]
Q_VALUES_S = [0, 1]

SEASONAL_PERIOD = 24

# Generate all non-seasonal combinations

expanded_arima_orders = list(product(
    P_VALUES_NS,
    D_VALUES_NS,
    Q_VALUES_NS
))

# Generate all seasonal combinations

expanded_seasonal_orders = [
    (P, D, Q, SEASONAL_PERIOD)
    for P, D, Q in product(
        P_VALUES_S,
        D_VALUES_S,
        Q_VALUES_S
    )
]

# Generate the complete SARIMA parameter grid

expanded_sarima_candidates = list(product(
    expanded_arima_orders,
    expanded_seasonal_orders
))

# Validate parameter combinations

assert len(expanded_arima_orders) == 147
assert len(expanded_seasonal_orders) == 8
assert len(expanded_sarima_candidates) == 1176

assert len(set(expanded_arima_orders)) == 147
assert len(set(expanded_sarima_candidates)) == 1176

# Prepare chronological development datasets

VALIDATION_DAYS = 14
VALIDATION_HOURS = VALIDATION_DAYS * 24

SEARCH_DAYS = 90
SEARCH_HOURS = SEARCH_DAYS * 24

expanded_development = train_clean.iloc[
    :-VALIDATION_HOURS
].copy()

expanded_validation = train_clean.iloc[
    -VALIDATION_HOURS:
].copy()

expanded_search_train = expanded_development.iloc[
    -SEARCH_HOURS:
].copy()

# Validate chronological separation

assert len(expanded_development) == 33894
assert len(expanded_validation) == 336
assert len(expanded_search_train) == 2160
assert len(test) == 336

assert expanded_search_train.index.max() < (
    expanded_validation.index.min()
)

assert expanded_validation.index.max() < (
    test.index.min()
)

assert expanded_search_train.isna().sum() == 0
assert expanded_validation.isna().sum() == 0

assert np.isfinite(expanded_search_train).all()

# Check consistency with the previous search dataset

if "search_train" in globals():

    assert expanded_search_train.index.equals(
        search_train.index
    )

    assert np.allclose(
        expanded_search_train.to_numpy(),
        search_train.to_numpy()
    )

    print("\nPrevious search window reproduced successfully.")

# Create permanent checkpoint directory

SEARCH_DIR = (
    PROJECT_DIR
    / "models"
    / "expanded_parameter_search"
)

SEARCH_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ARIMA_CHECKPOINT = (
    SEARCH_DIR / "expanded_arima_checkpoint.csv"
)

SARIMA_CHECKPOINT = (
    SEARCH_DIR / "expanded_sarima_checkpoint.csv"
)

# Prepare non-seasonal parameter grid

expanded_arima_grid = pd.DataFrame(
    expanded_arima_orders,
    columns=["p", "d", "q"]
)

# Prepare complete seasonal parameter grid

expanded_sarima_grid = pd.DataFrame([
    {
        "p": order[0],
        "d": order[1],
        "q": order[2],
        "P": seasonal_order[0],
        "D": seasonal_order[1],
        "Q": seasonal_order[2],
        "s": seasonal_order[3]
    }
    for order, seasonal_order
    in expanded_sarima_candidates
])

# Save parameter grids

expanded_arima_grid.to_csv(
    SEARCH_DIR / "expanded_arima_grid.csv",
    index=False
)

expanded_sarima_grid.to_csv(
    SEARCH_DIR / "expanded_sarima_grid.csv",
    index=False
)

expanded_search_train.to_pickle(
    SEARCH_DIR / "expanded_search_train.pkl"
)

# Record search configuration and dataset fingerprint

search_fingerprint = hashlib.sha256(
    pd.util.hash_pandas_object(
        expanded_search_train,
        index=True
    ).to_numpy().tobytes()
).hexdigest()

expanded_search_config = {
    "p_values": P_VALUES_NS,
    "d_values": D_VALUES_NS,
    "q_values": Q_VALUES_NS,
    "P_values": P_VALUES_S,
    "D_values": D_VALUES_S,
    "Q_values": Q_VALUES_S,
    "seasonal_period": SEASONAL_PERIOD,
    "search_days": SEARCH_DAYS,
    "search_observations": len(expanded_search_train),
    "search_start": str(expanded_search_train.index.min()),
    "search_end": str(expanded_search_train.index.max()),
    "validation_observations": len(expanded_validation),
    "arima_combinations": len(expanded_arima_orders),
    "sarima_combinations": len(expanded_sarima_candidates),
    "dataset_fingerprint": search_fingerprint
}

config_path = SEARCH_DIR / "search_configuration.json"

# Prevent accidental reuse of incompatible checkpoints

if config_path.exists():

    with open(config_path, "r") as file:
        previous_config = json.load(file)

    assert previous_config == expanded_search_config, (
        "Existing search configuration differs. "
        "Inspect checkpoints before continuing."
    )

elif ARIMA_CHECKPOINT.exists() or SARIMA_CHECKPOINT.exists():

    raise RuntimeError(
        "Existing checkpoints have no verified configuration."
    )

else:

    with open(config_path, "w") as file:
        json.dump(
            expanded_search_config,
            file,
            indent=4
        )

# Display parameter configuration

print("\nNON-SEASONAL PARAMETER RANGES")

print("p:", P_VALUES_NS)
print("d:", D_VALUES_NS)
print("q:", Q_VALUES_NS)

print("\nSEASONAL PARAMETER RANGES")

print("P:", P_VALUES_S)
print("D:", D_VALUES_S)
print("Q:", Q_VALUES_S)
print("Seasonal period:", SEASONAL_PERIOD)

print("\nPARAMETER SEARCH SPACE")

print(
    "Non-seasonal combinations:",
    len(expanded_arima_orders)
)

print(
    "Seasonal configurations:",
    len(expanded_seasonal_orders)
)

print(
    "Total SARIMA combinations:",
    len(expanded_sarima_candidates)
)

# Display chronological dataset configuration

dataset_configuration = pd.DataFrame([
    {
        "Dataset": name,
        "Observations": len(series),
        "Start": series.index.min(),
        "End": series.index.max(),
        "Missing": series.isna().sum()
    }
    for name, series in [
        ("Full training", train_clean),
        ("Development", expanded_development),
        ("Search", expanded_search_train),
        ("Validation", expanded_validation),
        ("Test", test)
    ]
])

print("\nCHRONOLOGICAL DATASET CONFIGURATION")

display(dataset_configuration)

# Display sample candidate configurations

print("\nFIRST 10 NON-SEASONAL COMBINATIONS")

display(expanded_arima_grid.head(10))

print("\nFIRST 10 SARIMA COMBINATIONS")

display(expanded_sarima_grid.head(10))

print("\nLAST 5 SARIMA COMBINATIONS")

display(expanded_sarima_grid.tail(5))

# Report checkpoint availability

print("\nCHECKPOINT CONFIGURATION")

print("Checkpoint directory:", SEARCH_DIR)

print(
    "Existing ARIMA checkpoint:",
    ARIMA_CHECKPOINT.exists()
)

print(
    "Existing SARIMA checkpoint:",
    SARIMA_CHECKPOINT.exists()
)

print("\nAll parameter and dataset validation checks passed.")

print("Search configuration saved to Google Drive.")

print("\nExpanded parameter search preparation completed successfully.")

# ===== Notebook cell 136 (zero-based) =====
# Exhaustive ARIMA parameter search with checkpointing

import os
import time
import warnings
import numpy as np
import pandas as pd
import statsmodels

from statsmodels.tsa.arima.model import ARIMA

start_time = time.time()

print("=" * 65)
print("EXHAUSTIVE ARIMA PARAMETER SEARCH")
print("=" * 65)

# Search settings

MAX_ITER = 100
TOTAL_CANDIDATES = len(expanded_arima_orders)

assert TOTAL_CANDIDATES == 147
assert len(expanded_search_train) == 2160
assert expanded_search_train.isna().sum() == 0

search_std = expanded_search_train.std()
search_max = expanded_search_train.abs().max()

print("Total parameter combinations:", TOTAL_CANDIDATES)
print("Search observations:", len(expanded_search_train))
print("Maximum iterations:", MAX_ITER)
print("Statsmodels version:", statsmodels.__version__)
print("Checkpoint:", ARIMA_CHECKPOINT)

# Record estimation settings for reproducibility

fit_settings = {
    "maxiter": MAX_ITER,
    "trend": "n",
    "enforce_stationarity": True,
    "enforce_invertibility": True,
    "statsmodels_version": statsmodels.__version__,
    "dataset_fingerprint": search_fingerprint,
    "stability_multiplier": 10
}

settings_path = SEARCH_DIR / "arima_fit_settings.json"

if settings_path.exists():

    with open(settings_path, "r") as file:
        assert json.load(file) == fit_settings, (
            "Checkpoint estimation settings differ."
        )

else:

    assert not ARIMA_CHECKPOINT.exists()

    with open(settings_path, "w") as file:
        json.dump(fit_settings, file, indent=4)

# Restore completed search results if available

if ARIMA_CHECKPOINT.exists():

    checkpoint_df = pd.read_csv(ARIMA_CHECKPOINT)

    assert not checkpoint_df.duplicated(
        subset=["p", "d", "q"]
    ).any()

    search_records = checkpoint_df.to_dict("records")

    completed_orders = {
        (int(row["p"]), int(row["d"]), int(row["q"]))
        for row in search_records
    }

    assert completed_orders.issubset(
        set(expanded_arima_orders)
    )

    print("\nCheckpoint restored.")
    print("Previously attempted models:",
          len(completed_orders))

else:

    search_records = []
    completed_orders = set()

    print("\nStarting a new exhaustive search.")

initial_completed = len(completed_orders)

# Evaluate every parameter combination

for order in expanded_arima_orders:

    if order in completed_orders:
        continue

    model_start = time.time()

    record = {
        "p": order[0],
        "d": order[1],
        "q": order[2],
        "Order": str(order),
        "AIC": np.nan,
        "BIC": np.nan,
        "Log_Likelihood": np.nan,
        "Converged": False,
        "Stable": False,
        "Eligible": False,
        "Residual_Mean": np.nan,
        "Residual_Std": np.nan,
        "Forecast_Min": np.nan,
        "Forecast_Max": np.nan,
        "Warning_Count": 0,
        "Warnings": "",
        "Error": "",
        "Execution_Seconds": np.nan,
        "Status": "Failed"
    }

    try:

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            model = ARIMA(
                expanded_search_train,
                order=order,
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True
            )

            fitted = model.fit(
                method_kwargs={
                    "maxiter": MAX_ITER
                }
            )

            converged = bool(
                fitted.mle_retvals.get(
                    "converged", False
                )
            )

            # Exclude initialisation residuals

            burn_in = max(
                int(fitted.loglikelihood_burn),
                48
            )

            residuals = np.asarray(
                fitted.resid
            )[burn_in:]

            predictions = np.asarray(
                fitted.forecast(steps=24)
            )

            residual_mean = np.mean(residuals)
            residual_std = np.std(residuals, ddof=1)

            # Numerical stability checks

            stable = bool(
                np.isfinite(fitted.aic)
                and np.isfinite(fitted.bic)
                and np.isfinite(fitted.llf)
                and not np.isclose(fitted.llf, 0)
                and np.isfinite(fitted.params).all()
                and np.isfinite(residuals).all()
                and np.isfinite(predictions).all()
                and len(predictions) == 24
                and residual_std > 0
                and residual_std < 10 * search_std
                and np.max(np.abs(predictions))
                    < 10 * search_max
            )

            eligible = converged and stable

            record.update({
                "AIC": float(fitted.aic),
                "BIC": float(fitted.bic),
                "Log_Likelihood": float(fitted.llf),
                "Converged": converged,
                "Stable": stable,
                "Eligible": eligible,
                "Residual_Mean": residual_mean,
                "Residual_Std": residual_std,
                "Forecast_Min": predictions.min(),
                "Forecast_Max": predictions.max(),
                "Warning_Count": len(caught),
                "Warnings": " | ".join(
                    str(w.message) for w in caught
                ),
                "Status": (
                    "Eligible" if eligible
                    else "Non-convergent" if not converged
                    else "Numerically unstable"
                )
            })

            del fitted, model

    except Exception as error:

        record["Error"] = str(error)
        record["Status"] = "Failed"

    record["Execution_Seconds"] = (
        time.time() - model_start
    )

    search_records.append(record)
    completed_orders.add(order)

    # Save checkpoint after every attempted model

    checkpoint_df = pd.DataFrame(search_records)

    temporary_path = ARIMA_CHECKPOINT.with_suffix(".tmp")

    checkpoint_df.to_csv(
        temporary_path,
        index=False
    )

    os.replace(
        temporary_path,
        ARIMA_CHECKPOINT
    )

    # Calculate search progress

    completed = len(completed_orders)
    remaining = TOTAL_CANDIDATES - completed

    elapsed = time.time() - start_time
    session_completed = completed - initial_completed

    average_time = elapsed / max(session_completed, 1)

    estimated_remaining = (
        remaining * average_time / 60
    )

    aic_text = (
        f"{record['AIC']:.2f}"
        if np.isfinite(record["AIC"])
        else "N/A"
    )

    print(
        f"[{completed:3d}/{TOTAL_CANDIDATES}] "
        f"ARIMA{order} | "
        f"AIC: {aic_text} | "
        f"{record['Status']} | "
        f"Time: {record['Execution_Seconds']:.1f}s | "
        f"ETA: {estimated_remaining:.1f} min",
        flush=True
    )

# Assemble final search results

expanded_arima_results = pd.DataFrame(
    search_records
)

assert len(expanded_arima_results) == 147

assert not expanded_arima_results.duplicated(
    subset=["p", "d", "q"]
).any()

assert completed_orders == set(
    expanded_arima_orders
)

# Retain converged and numerically stable models

expanded_valid_arima = (
    expanded_arima_results.loc[
        expanded_arima_results["Eligible"] == True
    ]
    .sort_values("AIC")
    .reset_index(drop=True)
)

# Display search summary

print("\n" + "=" * 65)
print("EXHAUSTIVE ARIMA SEARCH SUMMARY")
print("=" * 65)

print("Required combinations:", TOTAL_CANDIDATES)
print("Attempted combinations:", len(completed_orders))

print(
    "Search coverage:",
    f"{len(completed_orders) / TOTAL_CANDIDATES:.2%}"
)

print(
    "Converged models:",
    expanded_arima_results["Converged"].sum()
)

print(
    "Numerically stable models:",
    expanded_arima_results["Stable"].sum()
)

print(
    "Eligible models:",
    len(expanded_valid_arima)
)

print("\nMODEL STATUS COUNTS")

display(
    expanded_arima_results["Status"]
    .value_counts()
    .to_frame("Count")
)

# Display highest-ranked models

ranking_columns = [
    "Order",
    "AIC",
    "BIC",
    "Log_Likelihood",
    "Converged",
    "Stable",
    "Residual_Std",
    "Execution_Seconds"
]

print("\nTOP 15 ELIGIBLE ARIMA MODELS BY AIC")

display(
    expanded_valid_arima[
        ranking_columns
    ].head(15).round(4)
)

# Identify strongest models for each differencing order

expanded_best_by_d = (
    expanded_valid_arima
    .groupby("d", sort=True)
    .head(1)
    .sort_values("d")
)

print("\nBEST ELIGIBLE MODEL FOR EACH DIFFERENCING ORDER")

display(
    expanded_best_by_d[
        ["d"] + ranking_columns
    ].round(4)
)

# Report excluded configurations

excluded_arima = expanded_arima_results.loc[
    expanded_arima_results["Eligible"] == False
].copy()

print("\nEXCLUDED MODEL CONFIGURATIONS")

display(
    excluded_arima[
        ["Order", "AIC", "Status", "Error"]
    ]
)

# Save complete search results

expanded_arima_results.to_csv(
    SEARCH_DIR / "expanded_arima_results.csv",
    index=False
)

expanded_valid_arima.to_csv(
    SEARCH_DIR / "expanded_arima_ranked.csv",
    index=False
)

expanded_best_by_d.to_csv(
    SEARCH_DIR / "expanded_arima_best_by_d.csv",
    index=False
)

excluded_arima.to_csv(
    SEARCH_DIR / "expanded_arima_excluded.csv",
    index=False
)

assert not expanded_valid_arima.empty, (
    "No eligible models. Inspect search diagnostics."
)

best_expanded_arima = expanded_valid_arima.iloc[0]

print("\nBEST ELIGIBLE NON-SEASONAL MODEL")

print("Order:", best_expanded_arima["Order"])
print("AIC:", round(best_expanded_arima["AIC"], 4))
print("BIC:", round(best_expanded_arima["BIC"], 4))

print(
    "\nTotal model estimation time:",
    round(
        expanded_arima_results[
            "Execution_Seconds"
        ].sum() / 60,
        2
    ),
    "minutes"
)

print(
    "Current session execution time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

print("\nAll 147 parameter combinations attempted.")
print("Search results saved to Google Drive.")
print("Exhaustive ARIMA parameter search completed.")

# ===== Notebook cell 139 (zero-based) =====
# Exhaustive seasonal SARIMA search with resumable batches

import os
import gc
import json
import time
import warnings
import numpy as np
import pandas as pd
import statsmodels

from statsmodels.tsa.statespace.sarimax import SARIMAX

start_time = time.time()

print("=" * 70)
print("EXHAUSTIVE SEASONAL SARIMA PARAMETER SEARCH")
print("=" * 70)

# Search settings

BATCH_SIZE = 200
SARIMA_MAX_ITER = 100

TOTAL_SARIMA_CANDIDATES = len(
    expanded_sarima_candidates
)

assert TOTAL_SARIMA_CANDIDATES == 1176
assert len(expanded_search_train) == 2160
assert expanded_search_train.isna().sum() == 0

search_std = expanded_search_train.std()
search_max = expanded_search_train.abs().max()

parameter_columns = [
    "p", "d", "q", "P", "D", "Q", "s"
]

print("Total configurations:", TOTAL_SARIMA_CANDIDATES)
print("Batch size:", BATCH_SIZE)
print("Maximum iterations:", SARIMA_MAX_ITER)
print("Search observations:", len(expanded_search_train))
print("Statsmodels version:", statsmodels.__version__)

# Record estimation settings

sarima_fit_settings = {
    "maxiter": SARIMA_MAX_ITER,
    "trend": "n",
    "enforce_stationarity": True,
    "enforce_invertibility": True,
    "low_memory": True,
    "statsmodels_version": statsmodels.__version__,
    "dataset_fingerprint": search_fingerprint,
    "stability_multiplier": 10
}

sarima_settings_path = (
    SEARCH_DIR / "sarima_fit_settings.json"
)

if sarima_settings_path.exists():

    with open(sarima_settings_path, "r") as file:

        assert json.load(file) == sarima_fit_settings, (
            "Existing estimation settings differ."
        )

else:

    assert not SARIMA_CHECKPOINT.exists()

    with open(sarima_settings_path, "w") as file:

        json.dump(
            sarima_fit_settings,
            file,
            indent=4
        )

# Restore existing checkpoint

if SARIMA_CHECKPOINT.exists():

    seasonal_checkpoint_df = pd.read_csv(
        SARIMA_CHECKPOINT
    )

    assert not seasonal_checkpoint_df.duplicated(
        subset=parameter_columns
    ).any()

    seasonal_records = (
        seasonal_checkpoint_df.to_dict("records")
    )

    completed_sarima = {
        tuple(int(row[c]) for c in parameter_columns)
        for row in seasonal_records
    }

    print("\nExisting checkpoint restored.")

else:

    seasonal_records = []
    completed_sarima = set()

    print("\nStarting a new seasonal search.")

# Validate checkpoint configurations

required_sarima = {
    order + seasonal_order
    for order, seasonal_order
    in expanded_sarima_candidates
}

assert completed_sarima.issubset(required_sarima)

initial_completed = len(completed_sarima)

# Identify remaining configurations

remaining_candidates = [
    (order, seasonal_order)
    for order, seasonal_order
    in expanded_sarima_candidates
    if order + seasonal_order not in completed_sarima
]

batch_candidates = remaining_candidates[:BATCH_SIZE]

print("Previously attempted:", initial_completed)
print("Remaining configurations:", len(remaining_candidates))
print("Configurations in this batch:", len(batch_candidates))
print("Checkpoint:", SARIMA_CHECKPOINT)

# Estimate models in the current batch

for order, seasonal_order in batch_candidates:

    model_start = time.time()

    model = None
    fitted = None

    record = {
        "p": order[0],
        "d": order[1],
        "q": order[2],
        "P": seasonal_order[0],
        "D": seasonal_order[1],
        "Q": seasonal_order[2],
        "s": seasonal_order[3],
        "Order": str(order),
        "Seasonal_Order": str(seasonal_order),
        "AIC": np.nan,
        "BIC": np.nan,
        "Log_Likelihood": np.nan,
        "Converged": False,
        "Stable": False,
        "Eligible": False,
        "Residual_Mean": np.nan,
        "Residual_Std": np.nan,
        "Forecast_Min": np.nan,
        "Forecast_Max": np.nan,
        "Warning_Count": 0,
        "Warnings": "",
        "Error": "",
        "Execution_Seconds": np.nan,
        "Status": "Failed"
    }

    caught = []

    try:

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            model = SARIMAX(
                expanded_search_train,
                order=order,
                seasonal_order=seasonal_order,
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True
            )

            fitted = model.fit(
                disp=False,
                maxiter=SARIMA_MAX_ITER,
                low_memory=True
            )

            converged = bool(
                fitted.mle_retvals.get(
                    "converged", False
                )
            )

            record.update({
                "AIC": float(fitted.aic),
                "BIC": float(fitted.bic),
                "Log_Likelihood": float(fitted.llf),
                "Converged": converged
            })

            # Exclude initialisation residuals

            burn_in = max(
                int(fitted.loglikelihood_burn),
                48
            )

            residuals = np.asarray(
                fitted.resid
            )[burn_in:]

            predictions = np.asarray(
                fitted.forecast(steps=24)
            )

            residual_mean = np.mean(residuals)
            residual_std = np.std(residuals, ddof=1)

            # Numerical stability screening

            stable = bool(
                np.isfinite(fitted.aic)
                and np.isfinite(fitted.bic)
                and np.isfinite(fitted.llf)
                and not np.isclose(fitted.llf, 0)
                and np.isfinite(fitted.params).all()
                and np.isfinite(residuals).all()
                and np.isfinite(predictions).all()
                and len(predictions) == 24
                and residual_std > 0
                and residual_std < 10 * search_std
                and np.max(np.abs(predictions))
                    < 10 * search_max
            )

            eligible = converged and stable

            record.update({
                "Stable": stable,
                "Eligible": eligible,
                "Residual_Mean": residual_mean,
                "Residual_Std": residual_std,
                "Forecast_Min": predictions.min(),
                "Forecast_Max": predictions.max(),
                "Status": (
                    "Eligible" if eligible
                    else "Non-convergent" if not converged
                    else "Numerically unstable"
                )
            })

    except Exception as error:

        record["Error"] = str(error)
        record["Status"] = "Failed"

    finally:

        record["Warning_Count"] = len(caught)

        record["Warnings"] = " | ".join(
            str(w.message) for w in caught
        )

        del fitted, model
        gc.collect()

    record["Execution_Seconds"] = (
        time.time() - model_start
    )

    seasonal_records.append(record)

    completed_sarima.add(
        order + seasonal_order
    )

    # Save checkpoint after every attempted model

    seasonal_checkpoint_df = pd.DataFrame(
        seasonal_records
    )

    temporary_path = SARIMA_CHECKPOINT.with_suffix(
        ".tmp"
    )

    seasonal_checkpoint_df.to_csv(
        temporary_path,
        index=False
    )

    os.replace(
        temporary_path,
        SARIMA_CHECKPOINT
    )

    # Report progress

    completed = len(completed_sarima)

    batch_completed = completed - initial_completed

    elapsed = time.time() - start_time

    average_time = elapsed / max(batch_completed, 1)

    batch_remaining = (
        len(batch_candidates) - batch_completed
    )

    batch_eta = (
        batch_remaining * average_time / 60
    )

    aic_text = (
        f"{record['AIC']:.2f}"
        if np.isfinite(record["AIC"])
        else "N/A"
    )

    print(
        f"[{completed:4d}/{TOTAL_SARIMA_CANDIDATES}] "
        f"SARIMA{order}{seasonal_order} | "
        f"AIC: {aic_text} | "
        f"{record['Status']} | "
        f"Time: {record['Execution_Seconds']:.1f}s | "
        f"Batch ETA: {batch_eta:.1f} min",
        flush=True
    )

# Assemble cumulative results

expanded_sarima_results = pd.DataFrame(
    seasonal_records
)

assert len(expanded_sarima_results) == len(
    completed_sarima
)

assert not expanded_sarima_results.duplicated(
    subset=parameter_columns
).any()

expanded_valid_sarima = (
    expanded_sarima_results.loc[
        expanded_sarima_results["Eligible"] == True
    ]
    .sort_values("AIC")
    .reset_index(drop=True)
)

# Cumulative search summary

completed = len(completed_sarima)

remaining = TOTAL_SARIMA_CANDIDATES - completed

coverage = completed / TOTAL_SARIMA_CANDIDATES

print("\n" + "=" * 70)
print("SEASONAL SARIMA SEARCH SUMMARY")
print("=" * 70)

print("Required configurations:", TOTAL_SARIMA_CANDIDATES)
print("Previously attempted:", initial_completed)
print("Attempted in this batch:", completed - initial_completed)
print("Total attempted:", completed)
print("Remaining configurations:", remaining)
print("Search coverage:", f"{coverage:.2%}")

print(
    "Converged models:",
    expanded_sarima_results["Converged"].sum()
)

print(
    "Numerically stable models:",
    expanded_sarima_results["Stable"].sum()
)

print("Eligible models:", len(expanded_valid_sarima))

print("\nMODEL STATUS COUNTS")

display(
    expanded_sarima_results["Status"]
    .value_counts()
    .to_frame("Count")
)

# Display provisional AIC rankings

ranking_columns = [
    "Order",
    "Seasonal_Order",
    "AIC",
    "BIC",
    "Converged",
    "Stable",
    "Residual_Std",
    "Execution_Seconds"
]

print("\nTOP 15 ELIGIBLE SARIMA MODELS SO FAR")

display(
    expanded_valid_sarima[
        ranking_columns
    ].head(15).round(4)
)

# Best candidate for each differencing combination

expanded_sarima_best_by_d_D = (
    expanded_valid_sarima
    .groupby(["d", "D"], sort=True)
    .head(1)
    .sort_values(["d", "D"])
)

print("\nBEST AVAILABLE MODELS BY d AND D")

display(
    expanded_sarima_best_by_d_D[
        ["d", "D"] + ranking_columns
    ].round(4)
)

# Save cumulative search results

expanded_sarima_results.to_csv(
    SEARCH_DIR / "expanded_sarima_results.csv",
    index=False
)

expanded_valid_sarima.to_csv(
    SEARCH_DIR / "expanded_sarima_ranked.csv",
    index=False
)

expanded_sarima_best_by_d_D.to_csv(
    SEARCH_DIR / "expanded_sarima_best_by_d_D.csv",
    index=False
)

# Save excluded configurations

expanded_sarima_results.loc[
    expanded_sarima_results["Eligible"] == False
].to_csv(
    SEARCH_DIR / "expanded_sarima_excluded.csv",
    index=False
)

# Report best available model

if not expanded_valid_sarima.empty:

    best_expanded_sarima = (
        expanded_valid_sarima.iloc[0]
    )

    print("\nBEST ELIGIBLE SARIMA MODEL SO FAR")

    print("Order:", best_expanded_sarima["Order"])

    print(
        "Seasonal order:",
        best_expanded_sarima["Seasonal_Order"]
    )

    print(
        "AIC:",
        round(best_expanded_sarima["AIC"], 4)
    )

    print(
        "BIC:",
        round(best_expanded_sarima["BIC"], 4)
    )

# Computational cost

print(
    "\nCumulative model estimation time:",
    round(
        expanded_sarima_results[
            "Execution_Seconds"
        ].sum() / 60,
        2
    ),
    "minutes"
)

print(
    "Current batch execution time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

print("\nCheckpoint saved to Google Drive.")

# Determine completion status

if remaining == 0:

    assert completed_sarima == required_sarima

    print("\nAll 1,176 configurations attempted.")
    print("Exhaustive SARIMA search completed.")

else:

    print("\nCurrent batch completed successfully.")
    print("Search remains incomplete.")
    print("Rerun this cell to process the next batch.")

# ===== Notebook cell 141 (zero-based) =====
# Assess remaining SARIMA parameter coverage

import pandas as pd

checkpoint_df = pd.read_csv(SARIMA_CHECKPOINT)

fixed_seasonal_order = (1, 0, 1, 24)

parameter_columns = ["p", "d", "q", "P", "D", "Q", "s"]

completed_configurations = set(
    checkpoint_df[parameter_columns]
    .astype(int)
    .itertuples(index=False, name=None)
)

staged_sarima_candidates = [
    (order, fixed_seasonal_order)
    for order in expanded_arima_orders
]

staged_remaining_candidates = [
    (order, seasonal_order)
    for order, seasonal_order in staged_sarima_candidates
    if order + seasonal_order not in completed_configurations
]

total_required = len(staged_sarima_candidates)
remaining_required = len(staged_remaining_candidates)
completed_required = total_required - remaining_required

print("=" * 65)
print("STAGED SARIMA SEARCH COVERAGE")
print("=" * 65)

print(f"Previously attempted SARIMA models: {len(checkpoint_df)}")
print(f"Fixed seasonal order: {fixed_seasonal_order}")
print(f"Required non-seasonal combinations: {total_required}")
print(f"Already attempted at fixed seasonal order: {completed_required}")
print(f"Additional models required: {remaining_required}")

print(
    f"Current fixed-seasonal coverage: "
    f"{100 * completed_required / total_required:.2f}%"
)

print(
    f"Total configurations after staged search: "
    f"{len(checkpoint_df) + remaining_required}"
)

print(
    f"Additional configurations avoided: "
    f"{1176 - len(checkpoint_df) - remaining_required}"
)

print("\nFirst 10 remaining configurations:")

display(
    pd.DataFrame(
        [
            order + seasonal_order
            for order, seasonal_order
            in staged_remaining_candidates[:10]
        ],
        columns=parameter_columns
    )
)

print("\nCoverage assessment completed.")
print("No additional models have been fitted.")

# ===== Notebook cell 143 (zero-based) =====
# Step 47.4 - Complete the staged SARIMA parameter search

import os
import gc
import json
import time
import warnings
import numpy as np
import pandas as pd
import statsmodels

from statsmodels.tsa.statespace.sarimax import SARIMAX

# ============================================================
# 1. Search configuration
# ============================================================

BATCH_SIZE = 97
SARIMA_MAX_ITER = 100

fixed_seasonal_order = (1, 0, 1, 24)

parameter_columns = ["p", "d", "q", "P", "D", "Q", "s"]

TOTAL_SARIMA_CANDIDATES = len(expanded_sarima_candidates)

search_std = float(expanded_search_train.std())
search_max = float(expanded_search_train.abs().max())

search_start_time = time.time()

print("=" * 70)
print("STAGED SEASONAL SARIMA PARAMETER SEARCH")
print("=" * 70)

print(f"Full seasonal grid: {TOTAL_SARIMA_CANDIDATES}")
print(f"Fixed seasonal order: {fixed_seasonal_order}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Maximum iterations: {SARIMA_MAX_ITER}")
print(f"Search observations: {len(expanded_search_train)}")
print(f"Statsmodels version: {statsmodels.__version__}")

# ============================================================
# 2. Restore existing checkpoint
# ============================================================

assert SARIMA_CHECKPOINT.exists(), (
    "Existing SARIMA checkpoint not found. "
    "Do not restart the search before restoring it."
)

seasonal_checkpoint_df = pd.read_csv(SARIMA_CHECKPOINT)

assert not seasonal_checkpoint_df.duplicated(
    subset=parameter_columns
).any(), "Duplicate configurations detected."

seasonal_records = seasonal_checkpoint_df.to_dict("records")

completed_sarima = set(
    seasonal_checkpoint_df[parameter_columns]
    .astype(int)
    .itertuples(index=False, name=None)
)

required_sarima = {
    order + seasonal_order
    for order, seasonal_order in expanded_sarima_candidates
}

assert completed_sarima.issubset(required_sarima)

initial_completed = len(completed_sarima)

# Verify that previous estimation settings remain unchanged

settings_path = SEARCH_DIR / "sarima_fit_settings.json"

assert settings_path.exists(), "Previous fit settings not found."

with open(settings_path, "r") as f:
    previous_fit_settings = json.load(f)

assert previous_fit_settings == sarima_fit_settings, (
    "Previous estimation settings do not match."
)

# ============================================================
# 3. Identify only the required remaining configurations
# ============================================================

staged_sarima_candidates = [
    (order, fixed_seasonal_order)
    for order in expanded_arima_orders
]

staged_required = {
    order + seasonal_order
    for order, seasonal_order in staged_sarima_candidates
}

remaining_candidates = [
    (order, seasonal_order)
    for order, seasonal_order in staged_sarima_candidates
    if order + seasonal_order not in completed_sarima
]

batch_candidates = remaining_candidates[:BATCH_SIZE]

initial_fixed_completed = len(
    completed_sarima.intersection(staged_required)
)

print("\nExisting checkpoint successfully restored.")
print(f"Previously attempted models: {initial_completed}")
print(f"Required fixed-seasonal combinations: {len(staged_required)}")
print(f"Previously attempted at fixed order: {initial_fixed_completed}")
print(f"Additional required models: {len(remaining_candidates)}")
print(f"Models in this batch: {len(batch_candidates)}")
print(f"Checkpoint: {SARIMA_CHECKPOINT}")

print("\nStarting staged model estimation...\n")

batch_start_time = time.time()

# ============================================================
# 4. Estimate remaining SARIMA configurations
# ============================================================

for batch_index, (order, seasonal_order) in enumerate(
    batch_candidates, start=1
):

    model_start_time = time.time()

    p, d, q = order
    P, D, Q, s = seasonal_order

    configuration = order + seasonal_order

    record = {
        "p": p,
        "d": d,
        "q": q,
        "P": P,
        "D": D,
        "Q": Q,
        "s": s,
        "Order": str(order),
        "Seasonal_Order": str(seasonal_order),
        "AIC": np.nan,
        "BIC": np.nan,
        "Log_Likelihood": np.nan,
        "Converged": False,
        "Stable": False,
        "Eligible": False,
        "Residual_Mean": np.nan,
        "Residual_Std": np.nan,
        "Forecast_Min": np.nan,
        "Forecast_Max": np.nan,
        "Warning_Count": 0,
        "Warnings": "",
        "Error": "",
        "Execution_Seconds": np.nan,
        "Status": "Failed"
    }

    fitted_model = None
    model = None

    try:

        with warnings.catch_warnings(record=True) as captured_warnings:

            warnings.simplefilter("always")

            model = SARIMAX(
                expanded_search_train,
                order=order,
                seasonal_order=seasonal_order,
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True
            )

            fitted_model = model.fit(
                disp=False,
                maxiter=SARIMA_MAX_ITER,
                low_memory=True
            )

            # Information criteria

            aic = float(fitted_model.aic)
            bic = float(fitted_model.bic)
            llf = float(fitted_model.llf)

            converged = bool(
                fitted_model.mle_retvals.get("converged", False)
            )

            # Residual diagnostics

            burn = max(
                int(fitted_model.loglikelihood_burn),
                48
            )

            residuals = np.asarray(
                fitted_model.resid,
                dtype=float
            )[burn:]

            residual_mean = float(np.mean(residuals))
            residual_std = float(np.std(residuals, ddof=1))

            # Check numerical behaviour of 24-hour forecast

            predictions = np.asarray(
                fitted_model.forecast(steps=24),
                dtype=float
            )

            parameters = np.asarray(
                fitted_model.params,
                dtype=float
            )

            # Numerical stability criteria

            stable = bool(
                np.isfinite(aic)
                and np.isfinite(bic)
                and np.isfinite(llf)
                and not np.isclose(llf, 0.0)
                and np.all(np.isfinite(parameters))
                and len(residuals) > 0
                and np.all(np.isfinite(residuals))
                and len(predictions) == 24
                and np.all(np.isfinite(predictions))
                and residual_std > 0
                and residual_std < 10 * search_std
                and np.max(np.abs(predictions)) < 10 * search_max
            )

            eligible = bool(converged and stable)

            if eligible:
                status = "Eligible"
            elif not converged:
                status = "Non-convergent"
            else:
                status = "Unstable"

            record.update({
                "AIC": aic,
                "BIC": bic,
                "Log_Likelihood": llf,
                "Converged": converged,
                "Stable": stable,
                "Eligible": eligible,
                "Residual_Mean": residual_mean,
                "Residual_Std": residual_std,
                "Forecast_Min": float(np.min(predictions)),
                "Forecast_Max": float(np.max(predictions)),
                "Warning_Count": len(captured_warnings),
                "Warnings": " | ".join(
                    str(w.message) for w in captured_warnings
                ),
                "Status": status
            })

    except Exception as error:

        record["Error"] = str(error)
        record["Status"] = "Failed"

    finally:

        record["Execution_Seconds"] = (
            time.time() - model_start_time
        )

        # Retain completed model result

        seasonal_records.append(record)

        completed_sarima.add(configuration)

        # Save checkpoint after every attempted configuration

        checkpoint_df = pd.DataFrame(seasonal_records)

        temporary_checkpoint = SARIMA_CHECKPOINT.with_suffix(
            ".tmp"
        )

        checkpoint_df.to_csv(
            temporary_checkpoint,
            index=False
        )

        os.replace(
            temporary_checkpoint,
            SARIMA_CHECKPOINT
        )

        # Progress monitoring

        elapsed_minutes = (
            time.time() - batch_start_time
        ) / 60

        remaining_batch = len(batch_candidates) - batch_index

        eta_minutes = (
            elapsed_minutes / batch_index
        ) * remaining_batch

        fixed_completed = len(
            completed_sarima.intersection(staged_required)
        )

        print(
            f"[{batch_index:>3}/{len(batch_candidates)}] "
            f"SARIMA{order}{seasonal_order} | "
            f"AIC: {record['AIC']:.2f} | "
            f"{record['Status']} | "
            f"Time: {record['Execution_Seconds']:.1f}s | "
            f"Coverage: {fixed_completed}/147 | "
            f"ETA: {eta_minutes:.1f} min",
            flush=True
        )

        # Release model memory

        del fitted_model
        del model

        gc.collect()

# ============================================================
# 5. Combine and validate all search results
# ============================================================

expanded_sarima_results = pd.read_csv(SARIMA_CHECKPOINT)

assert not expanded_sarima_results.duplicated(
    subset=parameter_columns
).any(), "Duplicate model configurations detected."

completed_sarima = set(
    expanded_sarima_results[parameter_columns]
    .astype(int)
    .itertuples(index=False, name=None)
)

assert completed_sarima.issubset(required_sarima)

fixed_completed = len(
    completed_sarima.intersection(staged_required)
)

fixed_remaining = len(staged_required) - fixed_completed

# Rank eligible models using AIC

expanded_valid_sarima = (
    expanded_sarima_results.loc[
        expanded_sarima_results["Eligible"] == True
    ]
    .sort_values(["AIC", "BIC"])
    .reset_index(drop=True)
)

assert not expanded_valid_sarima.empty, (
    "No eligible SARIMA models available."
)

# Best models by ordinary and seasonal differencing

expanded_sarima_best_by_d_D = (
    expanded_valid_sarima
    .groupby(["d", "D"], sort=True)
    .head(1)
    .sort_values(["d", "D"])
)

# Excluded models

expanded_excluded_sarima = expanded_sarima_results.loc[
    expanded_sarima_results["Eligible"] == False
].copy()

# Best eligible model

best_expanded_sarima = expanded_valid_sarima.iloc[0]

# ============================================================
# 6. Display final search summary
# ============================================================

print("\n" + "=" * 70)
print("STAGED SARIMA SEARCH SUMMARY")
print("=" * 70)

print(f"Previously attempted: {initial_completed}")

print(
    f"Attempted in this batch: "
    f"{len(expanded_sarima_results) - initial_completed}"
)

print(f"Total attempted: {len(expanded_sarima_results)}")

print(f"Required fixed-seasonal combinations: {len(staged_required)}")
print(f"Completed fixed-seasonal combinations: {fixed_completed}")
print(f"Remaining required combinations: {fixed_remaining}")

print(
    f"Fixed-seasonal coverage: "
    f"{100 * fixed_completed / len(staged_required):.2f}%"
)

print(
    f"Full seasonal grid coverage: "
    f"{100 * len(expanded_sarima_results) / TOTAL_SARIMA_CANDIDATES:.2f}%"
)

print(
    f"Converged models: "
    f"{expanded_sarima_results['Converged'].sum()}"
)

print(
    f"Numerically stable models: "
    f"{expanded_sarima_results['Stable'].sum()}"
)

print(f"Eligible models: {len(expanded_valid_sarima)}")
print(f"Excluded models: {len(expanded_excluded_sarima)}")

print(
    f"Eligibility rate: "
    f"{100 * len(expanded_valid_sarima) / len(expanded_sarima_results):.2f}%"
)

print("\nMODEL STATUS COUNTS")

display(
    expanded_sarima_results["Status"]
    .value_counts()
    .to_frame("Count")
)

# ============================================================
# 7. Display ranked models
# ============================================================

display_columns = [
    "Order",
    "Seasonal_Order",
    "AIC",
    "BIC",
    "Converged",
    "Stable",
    "Residual_Std",
    "Execution_Seconds"
]

print("\nTOP 15 ELIGIBLE SARIMA MODELS")

display(
    expanded_valid_sarima[display_columns]
    .head(15)
    .round(4)
)

print("\nBEST MODELS BY d AND D")

display(
    expanded_sarima_best_by_d_D[
        ["d", "D"] + display_columns
    ].round(4)
)

# ============================================================
# 8. Best eligible SARIMA specification
# ============================================================

print("\n" + "=" * 70)
print("BEST ELIGIBLE SARIMA MODEL")
print("=" * 70)

print(f"Order: {best_expanded_sarima['Order']}")

print(
    f"Seasonal order: "
    f"{best_expanded_sarima['Seasonal_Order']}"
)

print(f"AIC: {best_expanded_sarima['AIC']:.4f}")
print(f"BIC: {best_expanded_sarima['BIC']:.4f}")

print(
    f"Residual standard deviation: "
    f"{best_expanded_sarima['Residual_Std']:.4f}"
)

print(f"Converged: {best_expanded_sarima['Converged']}")
print(f"Stable: {best_expanded_sarima['Stable']}")

# ============================================================
# 9. Save final staged search results
# ============================================================

expanded_sarima_results.to_csv(
    SEARCH_DIR / "expanded_sarima_results.csv",
    index=False
)

expanded_valid_sarima.to_csv(
    SEARCH_DIR / "expanded_sarima_ranked.csv",
    index=False
)

expanded_sarima_best_by_d_D.to_csv(
    SEARCH_DIR / "expanded_sarima_best_by_d_D.csv",
    index=False
)

expanded_excluded_sarima.to_csv(
    SEARCH_DIR / "expanded_sarima_excluded.csv",
    index=False
)

# Save fixed-seasonal coverage evidence

fixed_seasonal_results = expanded_sarima_results.loc[
    (expanded_sarima_results["P"] == 1)
    & (expanded_sarima_results["D"] == 0)
    & (expanded_sarima_results["Q"] == 1)
    & (expanded_sarima_results["s"] == 24)
].copy()

fixed_seasonal_results.to_csv(
    SEARCH_DIR / "fixed_seasonal_coverage.csv",
    index=False
)

# ============================================================
# 10. Execution time and final verification
# ============================================================

cumulative_estimation_minutes = (
    expanded_sarima_results["Execution_Seconds"].sum() / 60
)

current_batch_minutes = (
    time.time() - batch_start_time
) / 60

total_execution_minutes = (
    time.time() - search_start_time
) / 60

print("\n" + "=" * 70)
print("FINAL VERIFICATION")
print("=" * 70)

print(
    f"Cumulative model estimation time: "
    f"{cumulative_estimation_minutes:.2f} minutes"
)

print(
    f"Current batch execution time: "
    f"{current_batch_minutes:.2f} minutes"
)

print(
    f"Total cell execution time: "
    f"{total_execution_minutes:.2f} minutes"
)

print(
    f"Optional seasonal configurations not attempted: "
    f"{TOTAL_SARIMA_CANDIDATES - len(expanded_sarima_results)}"
)

print(f"\nResults saved to: {SEARCH_DIR}")
print("Checkpoint successfully saved to Google Drive.")

if fixed_remaining == 0:

    assert len(fixed_seasonal_results) == 147

    print("\nSUCCESS: All 147 required parameter combinations attempted.")
    print("Fixed-seasonal search coverage: 100%.")
    print("Staged SARIMA parameter search completed.")
    print("No further expansion of the seasonal grid is required.")

else:

    print(
        f"\nRemaining required configurations: {fixed_remaining}"
    )

    print("Rerun this cell to resume from the saved checkpoint.")

# ===== Notebook cell 144 (zero-based) =====
# Verify the completed SARIMA parameter search

import pandas as pd

SEARCH_DIR = MODEL_DIR / "expanded_parameter_search"
SARIMA_CHECKPOINT = SEARCH_DIR / "expanded_sarima_checkpoint.csv"

parameter_columns = ["p", "d", "q", "P", "D", "Q", "s"]

if SARIMA_CHECKPOINT.exists():

    checkpoint_df = pd.read_csv(SARIMA_CHECKPOINT)

    # Check for duplicate model configurations
    assert not checkpoint_df.duplicated(
        subset=parameter_columns
    ).any(), "Duplicate configurations detected."

    # Check coverage of the required parameter combinations
    fixed_seasonal_results = checkpoint_df.loc[
        (checkpoint_df["P"] == 1)
        & (checkpoint_df["D"] == 0)
        & (checkpoint_df["Q"] == 1)
        & (checkpoint_df["s"] == 24)
    ].copy()

    completed_fixed = len(fixed_seasonal_results)
    remaining_fixed = 147 - completed_fixed

    print("SARIMA parameter search verification")
    print("-" * 50)

    print("Total models attempted:", len(checkpoint_df))
    print(f"Required combinations completed: {completed_fixed}/147")
    print("Required combinations remaining:", remaining_fixed)
    print(f"Required coverage: {100 * completed_fixed / 147:.2f}%")

    print("\nModel status counts:")
    display(
        checkpoint_df["Status"].value_counts().to_frame("Count")
    )

    print("\nBest five eligible models:")
    display(
        checkpoint_df.loc[checkpoint_df["Eligible"] == True]
        .sort_values("AIC")
        [["Order", "Seasonal_Order", "AIC", "BIC"]]
        .head(5)
    )

    if remaining_fixed == 0:
        print("\nRequired parameter search completed.")
    else:
        print(f"\n{remaining_fixed} required configurations remain.")

else:
    print("No saved SARIMA checkpoint is available.")
    print("The parameter search must be completed before verification.")

# ===== Notebook cell 145 (zero-based) =====
# Temporary recovery - Restore modelling environment

import os
import gc
import json
import time
import warnings
import hashlib

# ===== Notebook cell 147 (zero-based) =====
# Temporary recovery - Verify runtime readiness

required_variables = [
    "hourly",
    "train_clean",
    "test",
    "expanded_development",
    "expanded_validation",
    "expanded_search_train",
    "expanded_sarima_candidates",
    "expanded_sarima_results",
    "expanded_valid_sarima",
    "expanded_selected_order",
    "expanded_selected_seasonal_order",
    "forecast_results",
    "model_results",
    "evaluate_forecast",
    "SARIMAX",
    "SEARCH_DIR",
    "OUTPUT_DIR",
    "MODEL_DIR",
    "FIGURE_DIR"
]

print("=" * 65)
print("RUNTIME READINESS CHECK")
print("=" * 65)

missing_variables = []

for variable in required_variables:
    if variable in globals():
        print(f"[OK] {variable}")
    else:
        print(f"[MISSING] {variable}")
        missing_variables.append(variable)

print("\n" + "=" * 65)

if not missing_variables:

    print("SUCCESS: All required variables are available.")

    print(f"\nTraining observations: {len(train_clean)}")
    print(f"Search observations: {len(expanded_search_train)}")
    print(f"Validation observations: {len(expanded_validation)}")
    print(f"Test observations: {len(test)}")

    print(f"\nSelected order: {expanded_selected_order}")
    print(f"Selected seasonal order: {expanded_selected_seasonal_order}")

    print(f"SARIMA configurations: {len(expanded_sarima_results)}")
    print(f"Eligible models: {len(expanded_valid_sarima)}")

    print("\nExisting model comparison:")
    display(model_results.round(4))

    print("\nREADY FOR STEP 48.")

else:
    print(f"Missing variables: {len(missing_variables)}")
    print("Runtime recovery is required before Step 48.")

print("=" * 65)
print("No models have been refitted.")

# ===== Notebook cell 148 (zero-based) =====
# Prepare the completed parameter search results for model evaluation

import os
import gc
import json
import time
import warnings
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels

from pathlib import Path
from itertools import product
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

np.random.seed(42)
sns.set_theme(style="whitegrid")

# Use the central project directories
SEARCH_DIR = MODEL_DIR / "expanded_parameter_search"

ARIMA_CHECKPOINT = SEARCH_DIR / "expanded_arima_checkpoint.csv"
SARIMA_CHECKPOINT = SEARCH_DIR / "expanded_sarima_checkpoint.csv"

for directory in [
    DATA_DIR, OUTPUT_DIR, FIGURE_DIR, MODEL_DIR, SEARCH_DIR
]:
    assert directory.exists(), f"Missing directory: {directory}"

# Load the prepared datasets
hourly = pd.read_pickle(DATA_DIR / "hourly_dataset.pkl")
train_original = pd.read_pickle(DATA_DIR / "train_original.pkl")
train_clean = pd.read_pickle(DATA_DIR / "train_clean.pkl")
test = pd.read_pickle(DATA_DIR / "test_dataset.pkl")

train = train_original.copy()
target = hourly["Global_active_power"].copy().asfreq("h")

# Forecasting and validation configuration
FORECAST_HORIZON = 24
TEST_DAYS = 14
TEST_HOURS = TEST_DAYS * FORECAST_HORIZON

VALIDATION_DAYS = 14
VALIDATION_HOURS = VALIDATION_DAYS * 24

SEARCH_DAYS = 90
SEARCH_HOURS = SEARCH_DAYS * 24

test_start = test.index.min()
test_end = test.index.max()

# Prepare chronological development and validation datasets
expanded_development = train_clean.iloc[
    :-VALIDATION_HOURS
].copy()

expanded_validation = train_clean.iloc[
    -VALIDATION_HOURS:
].copy()

expanded_search_train = pd.read_pickle(
    SEARCH_DIR / "expanded_search_train.pkl"
)

sarima_train = expanded_development.copy()
sarima_validation = expanded_validation.copy()
search_train = expanded_search_train.copy()

# Verify the chronological partitions
assert expanded_search_train.equals(
    expanded_development.iloc[-SEARCH_HOURS:]
), "Search sample mismatch."

assert len(train_clean) == 34230
assert len(expanded_search_train) == SEARCH_HOURS
assert len(expanded_validation) == VALIDATION_HOURS
assert len(test) == TEST_HOURS

assert expanded_development.index.max() < expanded_validation.index.min()
assert expanded_validation.index.max() < test.index.min()

assert not train_clean.isna().any()
assert not test.isna().any()

# Define the parameter search space
P_VALUES_NS = list(range(7))
D_VALUES_NS = list(range(3))
Q_VALUES_NS = list(range(7))

P_VALUES_S = [0, 1]
D_VALUES_S = [0, 1]
Q_VALUES_S = [0, 1]

SEASONAL_PERIOD = 24

expanded_arima_orders = list(
    product(P_VALUES_NS, D_VALUES_NS, Q_VALUES_NS)
)

expanded_seasonal_orders = [
    (P, D, Q, SEASONAL_PERIOD)
    for P, D, Q in product(
        P_VALUES_S, D_VALUES_S, Q_VALUES_S
    )
]

expanded_sarima_candidates = list(
    product(expanded_arima_orders, expanded_seasonal_orders)
)

with open(SEARCH_DIR / "sarima_fit_settings.json") as f:
    sarima_fit_settings = json.load(f)

# Identify the exact dataset used in the parameter search
search_fingerprint = hashlib.sha256(
    pd.util.hash_pandas_object(
        expanded_search_train,
        index=True
    ).to_numpy().tobytes()
).hexdigest()

assert len(expanded_arima_orders) == 147
assert len(expanded_sarima_candidates) == 1176

# Load and rank the completed ARIMA search
expanded_arima_results = pd.read_csv(ARIMA_CHECKPOINT)

expanded_valid_arima = (
    expanded_arima_results.loc[
        expanded_arima_results["Eligible"] == True
    ]
    .sort_values(["AIC", "BIC"])
    .reset_index(drop=True)
)

best_expanded_arima = expanded_valid_arima.iloc[0]

# Load and rank the completed SARIMA search
expanded_sarima_results = pd.read_csv(SARIMA_CHECKPOINT)

parameter_columns = ["p", "d", "q", "P", "D", "Q", "s"]

assert not expanded_sarima_results.duplicated(
    subset=parameter_columns
).any()

expanded_valid_sarima = (
    expanded_sarima_results.loc[
        expanded_sarima_results["Eligible"] == True
    ]
    .sort_values(["AIC", "BIC"])
    .reset_index(drop=True)
)

best_expanded_sarima = expanded_valid_sarima.iloc[0]

expanded_selected_order = tuple(
    int(best_expanded_sarima[col])
    for col in ["p", "d", "q"]
)

expanded_selected_seasonal_order = tuple(
    int(best_expanded_sarima[col])
    for col in ["P", "D", "Q", "s"]
)

# Verify coverage of the required parameter combinations
fixed_seasonal_results = expanded_sarima_results.loc[
    (expanded_sarima_results["P"] == 1)
    & (expanded_sarima_results["D"] == 0)
    & (expanded_sarima_results["Q"] == 1)
    & (expanded_sarima_results["s"] == 24)
].copy()

assert len(expanded_arima_results) == 147
assert len(fixed_seasonal_results) == 147

# Load previously generated forecasts and accuracy metrics
forecast_results = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results = pd.read_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

assert forecast_results.index.equals(test.index)

benchmark_names = [
    "Mean",
    "Naive",
    "Seasonal_Naive",
    "Weekly_Naive",
    "Drift"
]

benchmark_results = model_results.loc[
    benchmark_names
].copy()

benchmark_ranked = benchmark_results.sort_values("RMSE")
strongest_benchmark = benchmark_ranked.index[0]

# Check the existing forecast evaluation function
assert evaluate_forecast(
    [1, 2, 3], [1, 2, 3]
)["RMSE"] == 0

# Summarise the verified modelling configuration
print("Parameter search and forecasting verification")
print("=" * 60)

print("Hourly dataset shape:", hourly.shape)
print("Training observations:", len(train_clean))
print("Development observations:", len(expanded_development))
print("Search observations:", len(expanded_search_train))
print("Validation observations:", len(expanded_validation))
print("Test observations:", len(test))

print("\nTraining ends:", train_clean.index.max())
print("Test starts:", test.index.min())
print("Test ends:", test.index.max())

print("\nARIMA configurations:", len(expanded_arima_results))
print("SARIMA configurations:", len(expanded_sarima_results))
print("Eligible SARIMA models:", len(expanded_valid_sarima))
print(f"Required parameter coverage: {len(fixed_seasonal_results)}/147")

print("\nSelected order:", expanded_selected_order)
print("Selected seasonal order:", expanded_selected_seasonal_order)
print(f"Selected AIC: {best_expanded_sarima['AIC']:.4f}")
print(f"Selected BIC: {best_expanded_sarima['BIC']:.4f}")

print("\nStrongest benchmark:", strongest_benchmark)
print("Statsmodels version:", statsmodels.__version__)

print("\nModel comparison:")
display(model_results.round(4))

print("\nAll verification checks passed.")

# ===== Notebook cell 150 (zero-based) =====
# Step 48.2 - Rolling-origin validation of AIC-selected SARIMA

import time
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

start_time = time.time()

# 1. Verify configuration

assert expanded_selected_order == (2, 1, 6)
assert expanded_selected_seasonal_order == (1, 0, 1, 24)
assert len(expanded_search_train) == 2160
assert len(expanded_validation) == 336
assert expanded_validation.index.max() < test.index.min()
assert not expanded_search_train.isna().any()
assert not expanded_validation.isna().any()

assert (
    expanded_search_train.index.max() + pd.Timedelta(hours=1)
    == expanded_validation.index.min()
)

print("=" * 65)
print("AIC-SELECTED SARIMA VALIDATION")
print("=" * 65)
print("Order:", expanded_selected_order)
print("Seasonal order:", expanded_selected_seasonal_order)
print("Training observations:", len(expanded_search_train))
print("Validation observations:", len(expanded_validation))
print("Validation starts:", expanded_validation.index.min())
print("Validation ends:", expanded_validation.index.max())

# 2. Estimate selected model

print("\nFitting selected SARIMA model...", flush=True)

fit_start = time.time()

with warnings.catch_warnings(record=True) as captured_warnings:
    warnings.simplefilter("always")

    expanded_validation_model = SARIMAX(
        expanded_search_train,
        order=expanded_selected_order,
        seasonal_order=expanded_selected_seasonal_order,
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True
    )

    expanded_validation_fit = expanded_validation_model.fit(
        disp=False,
        maxiter=100,
        low_memory=True
    )

validation_converged = bool(
    expanded_validation_fit.mle_retvals.get("converged", False)
)

screening_aic = float(best_expanded_sarima["AIC"])
refitted_aic = float(expanded_validation_fit.aic)

print("\nMODEL ESTIMATION SUMMARY")
print("Converged:", validation_converged)
print(f"Screening AIC: {screening_aic:.4f}")
print(f"Refitted AIC: {refitted_aic:.4f}")
print(f"AIC difference: {refitted_aic-screening_aic:.6f}")
print(f"BIC: {expanded_validation_fit.bic:.4f}")
print(f"Log-likelihood: {expanded_validation_fit.llf:.4f}")
print(f"Fit time: {time.time()-fit_start:.2f} seconds")

for message in sorted(set(str(w.message) for w in captured_warnings)):
    print("Warning:", message)

assert validation_converged, "Model did not converge."
assert np.isfinite(expanded_validation_fit.params).all()
assert np.isfinite(refitted_aic)
assert np.isfinite(expanded_validation_fit.llf)
assert not np.isclose(expanded_validation_fit.llf, 0)

# 3. Numerical stability

burn_in = max(
    int(expanded_validation_fit.loglikelihood_burn), 48
)

expanded_validation_residuals = (
    expanded_validation_fit.resid.iloc[burn_in:].copy()
)

residual_std = expanded_validation_residuals.std()

assert np.isfinite(expanded_validation_residuals).all()
assert 0 < residual_std < 10 * expanded_search_train.std()

print("\nNUMERICAL STABILITY")
print(f"Residual mean: {expanded_validation_residuals.mean():.6f}")
print(f"Residual standard deviation: {residual_std:.6f}")
print("Numerical stability checks passed.")

if abs(refitted_aic - screening_aic) > 0.1:
    print("CAUTION: Refitted AIC differs from screening AIC.")

# Save fitted model and parameters immediately

expanded_validation_fit.params.to_csv(
    SEARCH_DIR / "aic_selected_sarima_validation_parameters.csv"
)

expanded_validation_fit.save(
    str(MODEL_DIR / "aic_selected_sarima_validation_fit.pkl")
)

print("Estimated model saved to Google Drive.")

# 4. Prepare model state for rolling validation

print("\nPreparing rolling forecast state...", flush=True)

validation_state = expanded_validation_model.filter(
    expanded_validation_fit.params,
    low_memory=False
)

expanded_sarima_validation_forecast = pd.Series(
    index=expanded_validation.index, dtype=float
)

weekly_validation_forecast = pd.Series(
    index=expanded_validation.index, dtype=float
)

expanded_daily_validation_records = []

# 5. Rolling-origin forecasts

print("\nROLLING-ORIGIN VALIDATION")
print("-" * 65)

for start in range(0, len(expanded_validation), 24):

    actual_block = expanded_validation.iloc[start:start + 24]

    predicted_block = validation_state.forecast(steps=24)

    assert predicted_block.index.equals(actual_block.index)
    assert np.isfinite(predicted_block).all()
    assert predicted_block.abs().max() < (
        10 * expanded_search_train.abs().max()
    )

    expanded_sarima_validation_forecast.loc[
        actual_block.index
    ] = predicted_block.to_numpy()

    history = pd.concat([
        expanded_search_train,
        expanded_validation.iloc[:start]
    ])

    weekly_validation_forecast.loc[
        actual_block.index
    ] = history.iloc[-168:-144].to_numpy()

    daily_metrics = evaluate_forecast(
        actual_block, predicted_block
    )

    expanded_daily_validation_records.append({
        "Forecast_Date": actual_block.index[0].date(),
        **daily_metrics
    })

    print(
        f"Day {start//24+1:02d}/14 | "
        f"{actual_block.index[0].date()} | "
        f"MAE: {daily_metrics['MAE']:.4f} | "
        f"RMSE: {daily_metrics['RMSE']:.4f}",
        flush=True
    )

    if start + 24 < len(expanded_validation):
        validation_state = validation_state.extend(actual_block)

# 6. Verify completed forecasts

assert len(expanded_sarima_validation_forecast) == 336
assert not expanded_sarima_validation_forecast.isna().any()
assert not weekly_validation_forecast.isna().any()
assert np.isfinite(expanded_sarima_validation_forecast).all()

assert expanded_sarima_validation_forecast.index.equals(
    expanded_validation.index
)

expanded_daily_validation_df = pd.DataFrame(
    expanded_daily_validation_records
)

assert len(expanded_daily_validation_df) == 14

# 7. Calculate validation metrics

expanded_sarima_validation_metrics = evaluate_forecast(
    expanded_validation,
    expanded_sarima_validation_forecast
)

weekly_validation_metrics = evaluate_forecast(
    expanded_validation,
    weekly_validation_forecast
)

# Previous rounded validation results

previous_sarima_validation_metrics = {
    "MAE": 0.5442,
    "RMSE": 0.7516,
    "MAPE (%)": 67.0136,
    "sMAPE (%)": 47.2390
}

previous_sarimax_validation_metrics = {
    "MAE": 0.5464,
    "RMSE": 0.7622,
    "MAPE (%)": 67.3411,
    "sMAPE (%)": 47.2577
}

expanded_validation_comparison = pd.DataFrame({
    "Weekly_Naive": weekly_validation_metrics,
    "SARIMA_Previous": previous_sarima_validation_metrics,
    "SARIMAX_Calendar_Previous": previous_sarimax_validation_metrics,
    "SARIMA_AIC_Selected": expanded_sarima_validation_metrics
}).T.sort_values("RMSE")

print("\nOVERALL VALIDATION PERFORMANCE")
display(expanded_validation_comparison.round(4))

# 8. Relative improvement

reference_results = expanded_validation_comparison.drop(
    index="SARIMA_AIC_Selected"
)

selected_metrics = expanded_validation_comparison.loc[
    "SARIMA_AIC_Selected"
]

expanded_validation_improvement = (
    (reference_results - selected_metrics)
    / reference_results
) * 100

print("\nRELATIVE IMPROVEMENT (%)")
print("Positive values indicate improved accuracy.")
display(expanded_validation_improvement.round(4))

# 9. Save results

expanded_validation_forecasts_df = pd.DataFrame({
    "Actual": expanded_validation,
    "Weekly_Naive": weekly_validation_forecast,
    "SARIMA_AIC_Selected": expanded_sarima_validation_forecast
})

expanded_validation_forecasts_df.to_csv(
    OUTPUT_DIR / "expanded_sarima_validation_forecasts.csv"
)

expanded_daily_validation_df.to_csv(
    OUTPUT_DIR / "expanded_sarima_daily_validation_results.csv",
    index=False
)

expanded_validation_comparison.to_csv(
    OUTPUT_DIR / "expanded_sarima_validation_comparison.csv"
)

expanded_validation_improvement.to_csv(
    OUTPUT_DIR / "expanded_sarima_validation_improvement.csv"
)

# 10. Final verification

print("\n" + "=" * 65)
print("FINAL VALIDATION VERIFICATION")
print("=" * 65)

print("Model converged:", validation_converged)
print("Forecast observations:", len(expanded_sarima_validation_forecast))
print("Forecast origins:", len(expanded_daily_validation_df))
print("Missing forecasts:", expanded_sarima_validation_forecast.isna().sum())
print("Negative forecasts:", (expanded_sarima_validation_forecast < 0).sum())
print(f"Minimum forecast: {expanded_sarima_validation_forecast.min():.6f}")
print(f"Maximum forecast: {expanded_sarima_validation_forecast.max():.6f}")

print(
    "Index alignment:",
    expanded_sarima_validation_forecast.index.equals(
        expanded_validation.index
    )
)

print(f"Total execution time: {(time.time()-start_time)/60:.2f} minutes")

print("\nValidation results saved to Google Drive.")
print("No final test forecasts generated.")
print("STEP 48.2 COMPLETED SUCCESSFULLY.")
print("=" * 65)

# ===== Notebook cell 153 (zero-based) =====
# Step 49.2 - Final estimation of AIC-selected SARIMA

import time
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

start_time = time.time()

# 1. Verify training configuration

assert len(train_clean) == 34230
assert len(test) == 336
assert not train_clean.isna().any()
assert train_clean.index.max() < test.index.min()

assert expanded_selected_order == (2, 1, 6)
assert expanded_selected_seasonal_order == (1, 0, 1, 24)

print("=" * 65)
print("FINAL AIC-SELECTED SARIMA ESTIMATION")
print("=" * 65)

print("Order:", expanded_selected_order)
print("Seasonal order:", expanded_selected_seasonal_order)
print("Training observations:", len(train_clean))
print("Training starts:", train_clean.index.min())
print("Training ends:", train_clean.index.max())
print("Maximum iterations: 150")
print("Test observations used: 0")

# 2. Construct final model

expanded_final_sarima_model = SARIMAX(
    train_clean,
    order=expanded_selected_order,
    seasonal_order=expanded_selected_seasonal_order,
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

# Use validated parameters as starting values

starting_parameters = expanded_validation_fit.params.copy()

assert list(starting_parameters.index) == (
    expanded_final_sarima_model.param_names
)

assert np.isfinite(starting_parameters).all()

print("\nStarting values recovered from validation model.")
print("Fitting model on complete training dataset...", flush=True)

# 3. Estimate final model

with warnings.catch_warnings(record=True) as captured_warnings:

    warnings.simplefilter("always")

    expanded_final_sarima_fit = (
        expanded_final_sarima_model.fit(
            start_params=starting_parameters.to_numpy(),
            disp=False,
            maxiter=150,
            low_memory=True
        )
    )

expanded_final_converged = bool(
    expanded_final_sarima_fit.mle_retvals.get(
        "converged", False
    )
)

print("\nMODEL ESTIMATION SUMMARY")
print("Converged:", expanded_final_converged)
print(f"AIC: {expanded_final_sarima_fit.aic:.4f}")
print(f"BIC: {expanded_final_sarima_fit.bic:.4f}")
print(f"Log-likelihood: {expanded_final_sarima_fit.llf:.4f}")
print("Estimated parameters:", len(expanded_final_sarima_fit.params))
print("Warnings captured:", len(captured_warnings))

for message in sorted(set(str(w.message) for w in captured_warnings)):
    print("Warning:", message)

# Save estimation attempt before further checks

expanded_final_sarima_fit.save(
    str(MODEL_DIR / "aic_selected_sarima_full_training_attempt.pkl")
)

assert expanded_final_converged, "Final model did not converge."
assert np.isfinite(expanded_final_sarima_fit.params).all()
assert np.isfinite(expanded_final_sarima_fit.aic)
assert np.isfinite(expanded_final_sarima_fit.bic)
assert np.isfinite(expanded_final_sarima_fit.llf)
assert not np.isclose(expanded_final_sarima_fit.llf, 0)

# 4. Extract residuals and check stability

burn_in = max(
    int(expanded_final_sarima_fit.loglikelihood_burn),
    48
)

expanded_final_sarima_residuals = (
    expanded_final_sarima_fit.resid.iloc[burn_in:].copy()
)

assert np.isfinite(expanded_final_sarima_residuals).all()

residual_std = expanded_final_sarima_residuals.std()

assert 0 < residual_std < 10 * train_clean.std()

print("\nRESIDUAL STABILITY CHECK")
print("Burn-in observations excluded:", burn_in)
print("Residual observations:", len(expanded_final_sarima_residuals))
print(f"Residual mean: {expanded_final_sarima_residuals.mean():.6f}")
print(f"Residual standard deviation: {residual_std:.6f}")
print("Numerical stability checks passed.")

# 5. Check autoregressive and moving-average roots

ar_roots = np.abs(expanded_final_sarima_fit.arroots)
ma_roots = np.abs(expanded_final_sarima_fit.maroots)

print("\nMODEL ROOT CHECK")
print(f"Minimum AR root modulus: {ar_roots.min():.6f}")
print(f"Minimum MA root modulus: {ma_roots.min():.6f}")
print("Stationary AR component:", bool(np.all(ar_roots > 1)))
print("Invertible MA component:", bool(np.all(ma_roots > 1)))

# 6. Extract estimated coefficients

expanded_final_sarima_coefficients = pd.DataFrame({
    "Coefficient": expanded_final_sarima_fit.params,
    "Standard_Error": expanded_final_sarima_fit.bse,
    "P_Value": expanded_final_sarima_fit.pvalues
})

expanded_final_sarima_coefficients["Significant_5%"] = (
    expanded_final_sarima_coefficients["P_Value"] < 0.05
)

print("\nESTIMATED MODEL COEFFICIENTS")

display(expanded_final_sarima_coefficients.round(6))

# 7. Compare full-training statistical models

expanded_statistical_comparison = pd.DataFrame({
    "SARIMA_Previous": {
        "Parameters": 6,
        "AIC": 58263.4478,
        "BIC": 58314.0887,
        "Residual_Std": 0.56706039
    },
    "SARIMAX_Calendar_Previous": {
        "Parameters": 13,
        "AIC": 58123.7957,
        "BIC": 58233.5177,
        "Residual_Std": 0.565798
    },
    "SARIMA_AIC_Selected": {
        "Parameters": len(expanded_final_sarima_fit.params),
        "AIC": expanded_final_sarima_fit.aic,
        "BIC": expanded_final_sarima_fit.bic,
        "Residual_Std": residual_std
    }
}).T

print("\nFULL-TRAINING STATISTICAL MODEL COMPARISON")

display(expanded_statistical_comparison.round(6))

# 8. Save final model and results

expanded_final_sarima_fit.save(
    str(MODEL_DIR / "aic_selected_sarima_final_fit.pkl")
)

expanded_final_sarima_fit.params.to_csv(
    MODEL_DIR / "aic_selected_sarima_final_parameters.csv"
)

expanded_final_sarima_coefficients.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_final_coefficients.csv"
)

expanded_final_sarima_residuals.to_pickle(
    OUTPUT_DIR / "aic_selected_sarima_final_residuals.pkl"
)

expanded_statistical_comparison.to_csv(
    OUTPUT_DIR / "expanded_statistical_model_comparison.csv"
)

with open(
    OUTPUT_DIR / "aic_selected_sarima_final_summary.txt",
    "w"
) as file:
    file.write(expanded_final_sarima_fit.summary().as_text())

# 9. Final verification

print("\n" + "=" * 65)
print("FINAL MODEL VERIFICATION")
print("=" * 65)

print("Model converged:", expanded_final_converged)
print("Training observations:", len(train_clean))
print("Residual observations:", len(expanded_final_sarima_residuals))
print("Missing residuals:", expanded_final_sarima_residuals.isna().sum())
print("Finite parameters:", np.isfinite(expanded_final_sarima_fit.params).all())
print("Final model saved:", (
    MODEL_DIR / "aic_selected_sarima_final_fit.pkl"
).exists())

print(f"Total execution time: {(time.time()-start_time)/60:.2f} minutes")

print("\nFinal model and results saved to Google Drive.")
print("Previous statistical models preserved.")
print("No test forecasts generated.")
print("STEP 49.2 COMPLETED SUCCESSFULLY.")
print("=" * 65)

# ===== Notebook cell 155 (zero-based) =====
# Step 49.3.2 - Residual diagnostics of AIC-selected SARIMA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.tsa.stattools import acf
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera

# 1. Prepare residuals

expanded_residuals = expanded_final_sarima_residuals.copy()

assert len(expanded_residuals) == 34182
assert not expanded_residuals.isna().any()
assert np.isfinite(expanded_residuals).all()

print("=" * 65)
print("AIC-SELECTED SARIMA RESIDUAL DIAGNOSTICS")
print("=" * 65)

# 2. Descriptive statistics and normality

jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(
    expanded_residuals
)

expanded_residual_summary = pd.DataFrame({
    "Statistic": [
        "Observations",
        "Mean",
        "Standard deviation",
        "Median",
        "Minimum",
        "Maximum",
        "Skewness",
        "Excess kurtosis",
        "Jarque-Bera statistic",
        "Jarque-Bera p-value"
    ],
    "Value": [
        len(expanded_residuals),
        expanded_residuals.mean(),
        expanded_residuals.std(),
        expanded_residuals.median(),
        expanded_residuals.min(),
        expanded_residuals.max(),
        skewness,
        kurtosis - 3,
        jb_stat,
        jb_pvalue
    ]
})

print("\nRESIDUAL SUMMARY")
display(expanded_residual_summary.round(6))

# 3. Ljung-Box autocorrelation tests

# Model degrees of freedom: p + q + P + Q
model_df = 2 + 6 + 1 + 1

expanded_ljung_box = acorr_ljungbox(
    expanded_residuals,
    lags=[12, 24, 48, 168],
    model_df=model_df,
    return_df=True
)

expanded_ljung_box["Reject_White_Noise_5%"] = (
    expanded_ljung_box["lb_pvalue"] < 0.05
)

print("\nLJUNG-BOX TEST")
print("Model degrees of freedom:", model_df)
display(expanded_ljung_box)

# 4. Residual autocorrelation

expanded_acf_values = acf(
    expanded_residuals,
    nlags=336,
    fft=True
)

selected_lags = [1, 2, 12, 24, 48, 72, 168, 336]

acf_bound = 1.96 / np.sqrt(len(expanded_residuals))

expanded_residual_acf = pd.DataFrame({
    "Lag": selected_lags,
    "ACF": [
        expanded_acf_values[lag]
        for lag in selected_lags
    ]
})

expanded_residual_acf["Outside_Approx_95%_Bound"] = (
    expanded_residual_acf["ACF"].abs() > acf_bound
)

print("\nRESIDUAL AUTOCORRELATION")
print(f"Approximate 95% bounds: +/- {acf_bound:.6f}")
display(expanded_residual_acf.round(6))

# 5. Correct coefficient significance classification

expanded_final_sarima_coefficients["Inference_Status"] = np.where(
    expanded_final_sarima_coefficients["P_Value"].isna(),
    "Undetermined",
    np.where(
        expanded_final_sarima_coefficients["P_Value"] < 0.05,
        "Significant",
        "Not significant"
    )
)

print("\nCOEFFICIENT INFERENCE STATUS")

display(
    expanded_final_sarima_coefficients[
        ["Coefficient", "Standard_Error", "P_Value", "Inference_Status"]
    ].round(6)
)

# 6. Compare residual properties

expanded_residual_comparison = pd.DataFrame({
    "SARIMA_Previous": {
        "Residual_Mean": -0.00343759,
        "Residual_Std": 0.56706039,
        "ACF_Lag_1": -0.009722,
        "ACF_Lag_24": -0.000579,
        "ACF_Lag_168": 0.079013,
        "ACF_Lag_336": 0.075880
    },
    "SARIMAX_Calendar_Previous": {
        "Residual_Mean": -0.003325,
        "Residual_Std": 0.565798,
        "ACF_Lag_1": -0.008158,
        "ACF_Lag_24": -0.000638,
        "ACF_Lag_168": 0.075242,
        "ACF_Lag_336": 0.072032
    },
    "SARIMA_AIC_Selected": {
        "Residual_Mean": expanded_residuals.mean(),
        "Residual_Std": expanded_residuals.std(),
        "ACF_Lag_1": expanded_acf_values[1],
        "ACF_Lag_24": expanded_acf_values[24],
        "ACF_Lag_168": expanded_acf_values[168],
        "ACF_Lag_336": expanded_acf_values[336]
    }
}).T

print("\nRESIDUAL MODEL COMPARISON")
display(expanded_residual_comparison.round(6))

# 7. Residual diagnostic visualisations

fig, axes = plt.subplots(3, 2, figsize=(17, 14))

# Residual time series

axes[0, 0].plot(
    expanded_residuals.index,
    expanded_residuals,
    linewidth=0.5,
    color="steelblue"
)

axes[0, 0].axhline(0, color="black", linestyle="--")
axes[0, 0].set_title("Residual Time Series")
axes[0, 0].set_ylabel("Residual (kW)")

# Residual distribution

axes[0, 1].hist(
    expanded_residuals,
    bins=80,
    density=True,
    alpha=0.7,
    color="steelblue",
    label="Observed residuals"
)

x = np.linspace(
    expanded_residuals.min(),
    expanded_residuals.max(),
    500
)

axes[0, 1].plot(
    x,
    stats.norm.pdf(
        x,
        expanded_residuals.mean(),
        expanded_residuals.std()
    ),
    color="darkred",
    linewidth=2,
    label="Normal distribution"
)

axes[0, 1].set_title("Residual Distribution")
axes[0, 1].set_xlabel("Residual (kW)")
axes[0, 1].legend()

# Normal Q-Q plot

stats.probplot(
    expanded_residuals,
    dist="norm",
    plot=axes[1, 0]
)

axes[1, 0].set_title("Normal Q-Q Plot")

# Short-term ACF

plot_acf(
    expanded_residuals,
    lags=48,
    zero=False,
    fft=True,
    ax=axes[1, 1]
)

axes[1, 1].set_title("Residual ACF: First 48 Hours")

# Extended ACF

plot_acf(
    expanded_residuals,
    lags=336,
    zero=False,
    fft=True,
    ax=axes[2, 0]
)

for lag in [24, 168, 336]:
    axes[2, 0].axvline(
        lag,
        color="darkred",
        linestyle="--",
        alpha=0.6
    )

axes[2, 0].set_title("Residual ACF: Daily and Weekly Dependence")

# Rolling residual volatility

rolling_residual_std = expanded_residuals.rolling(
    window=168,
    min_periods=168
).std()

axes[2, 1].plot(
    rolling_residual_std.index,
    rolling_residual_std,
    color="darkorange",
    linewidth=0.8
)

axes[2, 1].axhline(
    expanded_residuals.std(),
    color="black",
    linestyle="--",
    label="Overall residual SD"
)

axes[2, 1].set_title("Seven-Day Rolling Residual Volatility")
axes[2, 1].set_ylabel("Standard deviation (kW)")
axes[2, 1].legend()

fig.suptitle(
    "Residual Diagnostics: SARIMA(2,1,6)(1,0,1,24)",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig(
    FIGURE_DIR / "aic_selected_sarima_residual_diagnostics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 8. Save diagnostic results

expanded_residual_summary.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_residual_summary.csv",
    index=False
)

expanded_ljung_box.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_ljung_box.csv"
)

expanded_residual_acf.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_residual_acf.csv",
    index=False
)

expanded_residual_comparison.to_csv(
    OUTPUT_DIR / "expanded_residual_model_comparison.csv"
)

expanded_final_sarima_coefficients.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_final_coefficients.csv"
)

# 9. Final diagnostic verification

print("\n" + "=" * 65)
print("FINAL RESIDUAL DIAGNOSTIC VERIFICATION")
print("=" * 65)

print("Residual observations:", len(expanded_residuals))
print("Missing residuals:", expanded_residuals.isna().sum())
print("Finite residuals:", np.isfinite(expanded_residuals).all())
print("Normality rejected at 5%:", bool(jb_pvalue < 0.05))

print(
    "Ljung-Box rejections:",
    expanded_ljung_box["Reject_White_Noise_5%"].sum(),
    "/ 4"
)

print(
    "Undetermined coefficient significance:",
    (expanded_final_sarima_coefficients[
        "Inference_Status"
    ] == "Undetermined").sum()
)

print("\nDiagnostic tables and figure saved to Google Drive.")
print("No models have been refitted.")
print("STEP 49.3.2 COMPLETED SUCCESSFULLY.")
print("=" * 65)

# ===== Notebook cell 158 (zero-based) =====
# Step 50.2 - Test forecasting and 95% prediction intervals

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

start_time = time.time()

# 1. Verify configuration

assert expanded_final_converged
assert len(train_clean) == 34230
assert len(test) == 336
assert not test.isna().any()

assert (
    train_clean.index.max() + pd.Timedelta(hours=1)
    == test.index.min()
)

print("=" * 65)
print("AIC-SELECTED SARIMA TEST FORECASTING")
print("=" * 65)

print("Order:", expanded_selected_order)
print("Seasonal order:", expanded_selected_seasonal_order)
print("Test starts:", test.index.min())
print("Test ends:", test.index.max())
print("Forecast horizon: 24 hours")
print("Prediction interval level: 95%")

# 2. Prepare forecasting state without refitting

print("\nPreparing forecasting state...", flush=True)

expanded_test_state = expanded_final_sarima_model.filter(
    expanded_final_sarima_fit.params,
    low_memory=False
)

expanded_sarima_forecast = pd.Series(
    index=test.index,
    dtype=float,
    name="SARIMA_AIC_Selected"
)

expanded_sarima_lower = pd.Series(
    index=test.index,
    dtype=float
)

expanded_sarima_upper = pd.Series(
    index=test.index,
    dtype=float
)

expanded_daily_test_records = []

# 3. Rolling-origin forecasting

print("\nROLLING-ORIGIN TEST FORECASTS")
print("-" * 65)

for start in range(0, len(test), 24):

    actual_block = test.iloc[start:start + 24]

    prediction = expanded_test_state.get_forecast(
        steps=len(actual_block)
    )

    predicted_block = prediction.predicted_mean

    intervals = prediction.conf_int(alpha=0.05)

    lower = intervals.iloc[:, 0]
    upper = intervals.iloc[:, 1]

    assert predicted_block.index.equals(actual_block.index)
    assert intervals.index.equals(actual_block.index)
    assert np.isfinite(predicted_block).all()
    assert np.isfinite(intervals.to_numpy()).all()
    assert (lower <= predicted_block).all()
    assert (upper >= predicted_block).all()

    expanded_sarima_forecast.loc[actual_block.index] = (
        predicted_block.to_numpy()
    )

    expanded_sarima_lower.loc[actual_block.index] = (
        lower.to_numpy()
    )

    expanded_sarima_upper.loc[actual_block.index] = (
        upper.to_numpy()
    )

    daily_metrics = evaluate_forecast(
        actual_block,
        predicted_block
    )

    daily_coverage = 100 * (
        (actual_block >= lower) &
        (actual_block <= upper)
    ).mean()

    daily_width = (upper - lower).mean()

    expanded_daily_test_records.append({
        "Forecast_Date": actual_block.index[0].date(),
        **daily_metrics,
        "Coverage (%)": daily_coverage,
        "Mean_Interval_Width": daily_width
    })

    print(
        f"Day {start//24+1:02d}/14 | "
        f"{actual_block.index[0].date()} | "
        f"RMSE: {daily_metrics['RMSE']:.4f} | "
        f"Coverage: {daily_coverage:.2f}%",
        flush=True
    )

    # Update state only after observations become available

    if start + 24 < len(test):
        expanded_test_state = expanded_test_state.extend(
            actual_block
        )

# 4. Verify forecasts

assert not expanded_sarima_forecast.isna().any()
assert not expanded_sarima_lower.isna().any()
assert not expanded_sarima_upper.isna().any()

assert expanded_sarima_forecast.index.equals(test.index)

assert (expanded_sarima_lower <= expanded_sarima_upper).all()

expanded_daily_test_df = pd.DataFrame(
    expanded_daily_test_records
)

assert len(expanded_daily_test_df) == 14

# 5. Overall forecast accuracy

expanded_sarima_metrics = evaluate_forecast(
    test,
    expanded_sarima_forecast
)

forecast_results["SARIMA_AIC_Selected"] = (
    expanded_sarima_forecast
)

model_results.loc["SARIMA_AIC_Selected"] = (
    expanded_sarima_metrics
)

print("\nOVERALL MODEL COMPARISON")

display(
    model_results.sort_values("RMSE").round(4)
)

# 6. Prediction interval evaluation

covered = (
    (test >= expanded_sarima_lower) &
    (test <= expanded_sarima_upper)
)

interval_width = (
    expanded_sarima_upper - expanded_sarima_lower
)

below_interval = test < expanded_sarima_lower
above_interval = test > expanded_sarima_upper

alpha = 0.05

interval_score = (
    interval_width
    + (2 / alpha) * (
        expanded_sarima_lower - test
    ).clip(lower=0)
    + (2 / alpha) * (
        test - expanded_sarima_upper
    ).clip(lower=0)
)

expanded_interval_summary = pd.DataFrame({
    "Statistic": [
        "Nominal coverage (%)",
        "Empirical coverage (%)",
        "Observations covered",
        "Observations outside interval",
        "Below lower bound",
        "Above upper bound",
        "Mean interval width (kW)",
        "Minimum interval width (kW)",
        "Maximum interval width (kW)",
        "Mean interval score",
        "Negative lower bounds"
    ],
    "Value": [
        95,
        100 * covered.mean(),
        covered.sum(),
        (~covered).sum(),
        below_interval.sum(),
        above_interval.sum(),
        interval_width.mean(),
        interval_width.min(),
        interval_width.max(),
        interval_score.mean(),
        (expanded_sarima_lower < 0).sum()
    ]
})

print("\n95% PREDICTION INTERVAL EVALUATION")

display(expanded_interval_summary.round(4))

# 7. Coverage by forecast horizon

expanded_interval_results = pd.DataFrame({
    "Actual": test,
    "Forecast": expanded_sarima_forecast,
    "Lower_95": expanded_sarima_lower,
    "Upper_95": expanded_sarima_upper,
    "Covered": covered,
    "Interval_Width": interval_width,
    "Interval_Score": interval_score,
    "Horizon": np.tile(np.arange(1, 25), 14)
})

expanded_horizon_summary = (
    expanded_interval_results.groupby("Horizon")
    .agg(
        Coverage=("Covered", "mean"),
        Mean_Width=("Interval_Width", "mean"),
        Mean_Interval_Score=("Interval_Score", "mean")
    )
)

expanded_horizon_summary["Coverage"] *= 100

print("\nCOVERAGE BY FORECAST HORIZON")

display(expanded_horizon_summary.round(4))

# 8. Relative improvement

reference_models = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX"
]

reference_metrics = model_results.loc[reference_models]

expanded_test_improvement = (
    (
        reference_metrics
        - model_results.loc["SARIMA_AIC_Selected"]
    )
    / reference_metrics
) * 100

print("\nRELATIVE IMPROVEMENT (%)")
print("Positive values indicate improved accuracy.")

display(expanded_test_improvement.round(4))

# 9. Forecast visualisations

fig, axes = plt.subplots(3, 1, figsize=(17, 14))

axes[0].plot(
    test.index, test,
    color="black",
    linewidth=1,
    label="Actual"
)

axes[0].plot(
    expanded_sarima_forecast.index,
    expanded_sarima_forecast,
    color="steelblue",
    label="SARIMA forecast"
)

axes[0].fill_between(
    test.index,
    expanded_sarima_lower,
    expanded_sarima_upper,
    color="steelblue",
    alpha=0.20,
    label="95% prediction interval"
)

axes[0].set_title("14-Day Test Forecast and Prediction Intervals")
axes[0].set_ylabel("Electricity demand (kW)")
axes[0].legend()

# First three test days

first_days = test.index[:72]

axes[1].plot(
    first_days,
    test.loc[first_days],
    color="black",
    label="Actual"
)

axes[1].plot(
    first_days,
    expanded_sarima_forecast.loc[first_days],
    color="steelblue",
    label="Forecast"
)

axes[1].fill_between(
    first_days,
    expanded_sarima_lower.loc[first_days],
    expanded_sarima_upper.loc[first_days],
    color="steelblue",
    alpha=0.20,
    label="95% prediction interval"
)

axes[1].set_title("Detailed Forecast: First 72 Test Hours")
axes[1].set_ylabel("Electricity demand (kW)")
axes[1].legend()

# Coverage by horizon

axes[2].bar(
    expanded_horizon_summary.index,
    expanded_horizon_summary["Coverage"],
    color="steelblue"
)

axes[2].axhline(
    95,
    color="darkred",
    linestyle="--",
    label="Nominal 95% coverage"
)

axes[2].set_ylim(0, 105)
axes[2].set_xticks(range(1, 25))
axes[2].set_title("Empirical Coverage by Forecast Horizon")
axes[2].set_xlabel("Forecast horizon (hours)")
axes[2].set_ylabel("Coverage (%)")
axes[2].legend()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "aic_selected_sarima_test_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 10. Save results to Google Drive

expanded_interval_results.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_test_forecasts.csv"
)

expanded_interval_summary.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_interval_summary.csv",
    index=False
)

expanded_horizon_summary.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_horizon_coverage.csv"
)

expanded_daily_test_df.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_daily_test_results.csv",
    index=False
)

expanded_test_improvement.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_test_improvement.csv"
)

expanded_sarima_forecast.to_pickle(
    OUTPUT_DIR / "aic_selected_sarima_forecast.pkl"
)

forecast_results.to_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results.to_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

model_results.to_csv(
    OUTPUT_DIR / "model_comparison.csv"
)

forecast_results.to_csv(
    OUTPUT_DIR / "all_model_forecasts.csv"
)

# 11. Final verification

print("\n" + "=" * 65)
print("FINAL TEST FORECAST VERIFICATION")
print("=" * 65)

print("Forecast observations:", len(expanded_sarima_forecast))
print("Forecast origins:", len(expanded_daily_test_df))
print("Missing forecasts:", expanded_sarima_forecast.isna().sum())
print("Negative forecasts:", (expanded_sarima_forecast < 0).sum())
print("Index alignment:", expanded_sarima_forecast.index.equals(test.index))

print(f"Test MAE: {expanded_sarima_metrics['MAE']:.4f}")
print(f"Test RMSE: {expanded_sarima_metrics['RMSE']:.4f}")
print(f"Empirical coverage: {100 * covered.mean():.2f}%")
print(f"Mean interval width: {interval_width.mean():.4f} kW")

print(f"Total execution time: {(time.time()-start_time)/60:.2f} minutes")

print("\nResults and figures saved to Google Drive.")
print("Previous model results preserved.")
print("No model parameters have been re-estimated.")
print("STEP 50.2 COMPLETED SUCCESSFULLY.")
print("=" * 65)

# ===== Notebook cell 161 (zero-based) =====
# Step 51.2 - Standalone next-24-hour SARIMA forecast

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

start_time = time.time()

print("=" * 65)
print("STANDALONE NEXT-24-HOUR SARIMA FORECAST")
print("=" * 65)

# 1. Prepare all available historical observations

latest_observations = hourly["Global_active_power"].loc[
    hourly.index > train_clean.index.max()
].copy()

latest_observations = latest_observations.sort_index()

assert not latest_observations.isna().any()

full_available_history = pd.concat([
    train_clean,
    latest_observations
]).asfreq("h")

assert not full_available_history.isna().any()
assert not full_available_history.index.duplicated().any()

assert np.allclose(
    full_available_history.loc[test.index],
    test
)

latest_timestamp = full_available_history.index.max()

print("Historical observations:", len(full_available_history))
print("Latest available observation:", latest_timestamp)
print("Additional observations:", len(latest_observations))
print("Forecast horizon: 24 hours")
print("Parameter re-estimation: No")

# 2. Update model state using all available data

print("\nUpdating model state...", flush=True)

future_sarima_model = SARIMAX(
    full_available_history,
    order=expanded_selected_order,
    seasonal_order=expanded_selected_seasonal_order,
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

future_sarima_state = future_sarima_model.filter(
    expanded_final_sarima_fit.params,
    low_memory=False
)

# 3. Generate next-24-hour forecast

future_prediction = future_sarima_state.get_forecast(
    steps=24
)

future_mean = future_prediction.predicted_mean
future_intervals = future_prediction.conf_int(alpha=0.05)

future_sarima_forecast = pd.DataFrame({
    "Forecast_kW": future_mean,
    "Lower_95_kW": future_intervals.iloc[:, 0],
    "Upper_95_kW": future_intervals.iloc[:, 1]
})

future_sarima_forecast.index.name = "Datetime"

future_sarima_forecast["Interval_Width_kW"] = (
    future_sarima_forecast["Upper_95_kW"]
    - future_sarima_forecast["Lower_95_kW"]
)

# 4. Verify forecast integrity

expected_future_index = pd.date_range(
    start=latest_timestamp + pd.Timedelta(hours=1),
    periods=24,
    freq="h"
)

assert len(future_sarima_forecast) == 24

assert future_sarima_forecast.index.equals(
    expected_future_index
)

assert np.isfinite(
    future_sarima_forecast.to_numpy()
).all()

assert (
    future_sarima_forecast["Lower_95_kW"]
    <= future_sarima_forecast["Forecast_kW"]
).all()

assert (
    future_sarima_forecast["Upper_95_kW"]
    >= future_sarima_forecast["Forecast_kW"]
).all()

print("\nNEXT-24-HOUR FORECAST")

display(future_sarima_forecast.round(4))

# 5. Summarise expected electricity demand

peak_time = future_mean.idxmax()
minimum_time = future_mean.idxmin()

future_sarima_summary = pd.DataFrame({
    "Statistic": [
        "Mean forecast (kW)",
        "Minimum forecast (kW)",
        "Maximum forecast (kW)",
        "Estimated total energy (kWh)",
        "Mean interval width (kW)",
        "Negative point forecasts",
        "Negative lower bounds"
    ],
    "Value": [
        future_mean.mean(),
        future_mean.min(),
        future_mean.max(),
        future_mean.sum(),
        future_sarima_forecast["Interval_Width_kW"].mean(),
        (future_mean < 0).sum(),
        (future_sarima_forecast["Lower_95_kW"] < 0).sum()
    ]
})

print("\nFORECAST SUMMARY")

display(future_sarima_summary.round(4))

print("Expected peak demand time:", peak_time)
print("Expected minimum demand time:", minimum_time)

# 6. Visualise historical demand and future forecasts

recent_history = full_available_history.iloc[-72:]

fig, ax = plt.subplots(figsize=(16, 6))

ax.plot(
    recent_history.index,
    recent_history,
    color="black",
    linewidth=1.3,
    label="Historical demand"
)

ax.plot(
    future_mean.index,
    future_mean,
    color="steelblue",
    linewidth=2,
    marker="o",
    markersize=3,
    label="Next-24-hour forecast"
)

ax.fill_between(
    future_sarima_forecast.index,
    future_sarima_forecast["Lower_95_kW"],
    future_sarima_forecast["Upper_95_kW"],
    color="steelblue",
    alpha=0.20,
    label="95% prediction interval"
)

ax.axvline(
    latest_timestamp,
    color="darkred",
    linestyle="--",
    label="Forecast origin"
)

ax.axhline(
    0,
    color="grey",
    linestyle=":",
    alpha=0.6
)

ax.set_title(
    "Standalone 24-Hour Forecast: "
    "SARIMA(2,1,6)(1,0,1,24)"
)

ax.set_xlabel("Datetime")
ax.set_ylabel("Electricity demand (kW)")
ax.legend()
ax.grid(alpha=0.25)

plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "aic_selected_sarima_next_24_hours.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 7. Save forecast results

future_sarima_forecast.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_next_24_hours.csv"
)

future_sarima_summary.to_csv(
    OUTPUT_DIR / "aic_selected_sarima_future_summary.csv",
    index=False
)

future_sarima_forecast.to_pickle(
    OUTPUT_DIR / "aic_selected_sarima_future_forecast.pkl"
)

# 8. Final verification

print("\n" + "=" * 65)
print("FINAL STANDALONE FORECAST VERIFICATION")
print("=" * 65)

print("Latest historical observation:", latest_timestamp)
print("Forecast starts:", future_mean.index.min())
print("Forecast ends:", future_mean.index.max())
print("Forecast observations:", len(future_mean))
print("Missing forecasts:", future_mean.isna().sum())
print("Negative forecasts:", (future_mean < 0).sum())
print("Index alignment:", future_mean.index.equals(expected_future_index))
print("Prediction interval level: 95%")
print("Parameters re-estimated: No")

print(f"Execution time: {time.time()-start_time:.2f} seconds")

print("\nForecast and figure saved to Google Drive.")
print("Existing test evaluation results preserved.")
print("STEP 51.2 COMPLETED SUCCESSFULLY.")
print("=" * 65)

# ===== Notebook cell 164 (zero-based) =====
# Step 52.2 - Measured explanatory variable preparation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 65)
print("EXPLANATORY VARIABLE PREPARATION")
print("=" * 65)

# 1. Select required variables

target_column = "Global_active_power"

measured_variables = [
    "Global_reactive_power",
    "Voltage",
    "Global_intensity"
]

required_columns = [target_column] + measured_variables

assert all(col in hourly.columns for col in required_columns)

measured_data = (
    hourly[required_columns]
    .copy()
    .sort_index()
    .asfreq("h")
)

# 2. Preserve chronological partitions

measured_train_original = measured_data.loc[
    train_clean.index
].copy()

measured_test = measured_data.loc[
    test.index
].copy()

assert len(measured_train_original) == 34230
assert len(measured_test) == 336

assert (
    measured_train_original.index.max()
    < measured_test.index.min()
)

print("\nDATASET DIMENSIONS")
print("Training observations:", len(measured_train_original))
print("Test observations:", len(measured_test))
print("Measured explanatory variables:", len(measured_variables))

# 3. Examine missing values

measured_missing_summary = pd.DataFrame({
    "Training_Missing": measured_train_original.isna().sum(),
    "Training_Missing_Percentage": (
        measured_train_original.isna().mean() * 100
    ),
    "Test_Missing": measured_test.isna().sum()
})

print("\nMISSING VALUE SUMMARY")
display(measured_missing_summary.round(4))

# 4. Causal historical imputation

measured_train_clean = measured_train_original.copy()

measured_train_clean[target_column] = train_clean

measured_imputation_records = []

for column in measured_variables:

    values = measured_train_clean[column].to_numpy(
        dtype=float, copy=True
    )

    missing_positions = np.flatnonzero(np.isnan(values))

    counts = {
        "Weekly_Lag": 0,
        "Daily_Lag": 0,
        "Previous_Hour": 0
    }

    for i in missing_positions:

        if i >= 168 and np.isfinite(values[i - 168]):

            values[i] = values[i - 168]
            counts["Weekly_Lag"] += 1

        elif i >= 24 and np.isfinite(values[i - 24]):

            values[i] = values[i - 24]
            counts["Daily_Lag"] += 1

        elif i >= 1 and np.isfinite(values[i - 1]):

            values[i] = values[i - 1]
            counts["Previous_Hour"] += 1

        else:

            raise ValueError(
                f"No historical imputation available: {column}, {i}"
            )

    measured_train_clean[column] = values

    measured_imputation_records.append({
        "Variable": column,
        "Missing_Before": len(missing_positions),
        **counts,
        "Missing_After": np.isnan(values).sum()
    })

measured_imputation_summary = pd.DataFrame(
    measured_imputation_records
)

print("\nCAUSAL IMPUTATION SUMMARY")
display(measured_imputation_summary)

# 5. Verify data integrity

assert not measured_train_clean.isna().any().any()
assert np.isfinite(measured_train_clean.to_numpy()).all()

assert measured_train_clean.index.equals(train_clean.index)
assert measured_test.index.equals(test.index)

for column in measured_variables:

    observed_mask = measured_train_original[column].notna()

    assert np.allclose(
        measured_train_original.loc[observed_mask, column],
        measured_train_clean.loc[observed_mask, column]
    )

assert np.allclose(
    measured_train_clean[target_column],
    train_clean
)

# 6. Training-only descriptive statistics

measured_descriptive_statistics = (
    measured_train_clean.describe().T
)

print("\nTRAINING DESCRIPTIVE STATISTICS")
display(measured_descriptive_statistics.round(4))

# 7. Training-only correlation analysis

measured_correlation_matrix = (
    measured_train_clean.corr()
)

print("\nPEARSON CORRELATION MATRIX")
display(measured_correlation_matrix.round(4))

measured_target_correlations = (
    measured_correlation_matrix[target_column]
    .drop(target_column)
    .sort_values(ascending=False)
    .to_frame("Correlation_With_Target")
)

print("\nCORRELATION WITH ELECTRICITY DEMAND")
display(measured_target_correlations.round(4))

# 8. Visualise correlations and relationships

fig, axes = plt.subplots(2, 2, figsize=(15, 11))

sns.heatmap(
    measured_correlation_matrix,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    ax=axes[0, 0]
)

axes[0, 0].set_title("Training Correlation Matrix")

for ax, column in zip(
    axes.flatten()[1:],
    measured_variables
):

    ax.scatter(
        measured_train_clean[column],
        measured_train_clean[target_column],
        alpha=0.15,
        s=5,
        color="steelblue"
    )

    correlation = measured_correlation_matrix.loc[
        column, target_column
    ]

    ax.set_title(
        f"{column}\nPearson r = {correlation:.4f}"
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Global Active Power (kW)")
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "measured_variable_relationships.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 9. Save prepared datasets and results

measured_train_clean.to_pickle(
    DATA_DIR / "measured_train_clean.pkl"
)

measured_test.to_pickle(
    DATA_DIR / "measured_test.pkl"
)

measured_missing_summary.to_csv(
    OUTPUT_DIR / "measured_variable_missing_summary.csv"
)

measured_imputation_summary.to_csv(
    OUTPUT_DIR / "measured_variable_imputation_summary.csv",
    index=False
)

measured_descriptive_statistics.to_csv(
    OUTPUT_DIR / "measured_variable_descriptive_statistics.csv"
)

measured_correlation_matrix.to_csv(
    OUTPUT_DIR / "measured_variable_correlation_matrix.csv"
)

measured_target_correlations.to_csv(
    OUTPUT_DIR / "measured_variable_target_correlations.csv"
)

# 10. Final verification

print("\n" + "=" * 65)
print("FINAL EXPLANATORY VARIABLE VERIFICATION")
print("=" * 65)

print("Training shape:", measured_train_clean.shape)
print("Test shape:", measured_test.shape)
print("Training missing values:",
      measured_train_clean.isna().sum().sum())
print("Test missing values:",
      measured_test.isna().sum().sum())

print("Training index alignment:",
      measured_train_clean.index.equals(train_clean.index))

print("Test index alignment:",
      measured_test.index.equals(test.index))

print("Original observed values preserved: True")
print("Future observations used for imputation: No")
print("Correlation analysis: Training data only")
print("Models fitted: 0")

print("\nDatasets and figures saved to Google Drive.")
print("STEP 52.2 COMPLETED SUCCESSFULLY.")
print("=" * 65)

# ===== Notebook cell 167 (zero-based) =====
# Step 53.2 - Forecast-origin-safe feature engineering

import numpy as np
import pandas as pd

print("=" * 70)
print("SARIMAX FEATURE ENGINEERING")
print("=" * 70)

# 1. Combine chronological observations

measured_history = pd.concat([
    measured_train_clean,
    measured_test
]).sort_index().asfreq("h")

assert measured_history.index.is_unique
assert not measured_history.isna().any().any()

FORECAST_HORIZON = 24
WEEKLY_PERIOD = 168
FOURIER_K = 3

# 2. Calendar feature function

def create_sarimax_exog(index):

    index = pd.DatetimeIndex(index)

    features = pd.DataFrame(index=index)

    hour_of_week = (
        index.dayofweek * 24 + index.hour
    )

    features["Weekend"] = (
        index.dayofweek >= 5
    ).astype(float)

    for k in range(1, FOURIER_K + 1):

        angle = (
            2 * np.pi * k
            * hour_of_week / WEEKLY_PERIOD
        )

        features[f"Weekly_Sin_{k}"] = np.sin(angle)
        features[f"Weekly_Cos_{k}"] = np.cos(angle)

    return features.astype(float)


calendar_features = create_sarimax_exog(
    measured_history.index
)

calendar_columns = calendar_features.columns.tolist()

# 3. Historical measured-variable lags

lagged_features = pd.DataFrame(
    index=measured_history.index
)

for column in measured_variables:

    for lag in [24, 168]:

        lagged_features[f"{column}_Lag_{lag}"] = (
            measured_history[column].shift(lag)
        )

lagged_columns = lagged_features.columns.tolist()

# 4. Historical rolling-window features

rolling_features = pd.DataFrame(
    index=measured_history.index
)

for column in measured_variables:

    rolling_features[f"{column}_Rolling_Mean_24"] = (
        measured_history[column]
        .shift(24)
        .rolling(window=24, min_periods=24)
        .mean()
    )

rolling_columns = rolling_features.columns.tolist()

# 5. Combine operational explanatory features

operational_exog = pd.concat([
    calendar_features,
    lagged_features,
    rolling_features
], axis=1)

# Remove initial observations without sufficient history

operational_exog = operational_exog.dropna()

operational_columns = operational_exog.columns.tolist()

# 6. Construct separate conditional features

conditional_exog = pd.concat([
    calendar_features,
    measured_history[measured_variables]
], axis=1)

# Use identical timestamps for fair model comparison

conditional_exog = conditional_exog.loc[
    operational_exog.index
]

calendar_matched_exog = calendar_features.loc[
    operational_exog.index
]

# 7. Create aligned training and test partitions

operational_exog_train = operational_exog.loc[
    operational_exog.index.isin(train_clean.index)
].copy()

operational_exog_test = operational_exog.loc[
    test.index
].copy()

conditional_exog_train = conditional_exog.loc[
    operational_exog_train.index
].copy()

conditional_exog_test = conditional_exog.loc[
    test.index
].copy()

calendar_matched_train = calendar_matched_exog.loc[
    operational_exog_train.index
].copy()

calendar_matched_test = calendar_matched_exog.loc[
    test.index
].copy()

sarimax_matched_train = train_clean.loc[
    operational_exog_train.index
].copy()

# 8. Chronological development and validation split

VALIDATION_HOURS = 336

sarimax_matched_development = (
    sarimax_matched_train.iloc[:-VALIDATION_HOURS]
)

sarimax_matched_validation = (
    sarimax_matched_train.iloc[-VALIDATION_HOURS:]
)

operational_exog_development = (
    operational_exog_train.iloc[:-VALIDATION_HOURS]
)

operational_exog_validation = (
    operational_exog_train.iloc[-VALIDATION_HOURS:]
)

conditional_exog_development = (
    conditional_exog_train.iloc[:-VALIDATION_HOURS]
)

conditional_exog_validation = (
    conditional_exog_train.iloc[-VALIDATION_HOURS:]
)

calendar_matched_development = (
    calendar_matched_train.iloc[:-VALIDATION_HOURS]
)

calendar_matched_validation = (
    calendar_matched_train.iloc[-VALIDATION_HOURS:]
)

# 9. Verify forecast-origin availability

availability_records = []

for partition_name, partition_index in [
    ("Validation", sarimax_matched_validation.index),
    ("Test", test.index)
]:

    for start in range(
        0, len(partition_index), FORECAST_HORIZON
    ):

        forecast_index = partition_index[
            start:start + FORECAST_HORIZON
        ]

        assert len(forecast_index) == FORECAST_HORIZON

        forecast_origin = (
            forecast_index[0] - pd.Timedelta(hours=1)
        )

        latest_lag24_source = (
            forecast_index[-1] - pd.Timedelta(hours=24)
        )

        latest_lag168_source = (
            forecast_index[-1] - pd.Timedelta(hours=168)
        )

        latest_rolling_source = (
            forecast_index[-1] - pd.Timedelta(hours=24)
        )

        assert latest_lag24_source <= forecast_origin
        assert latest_lag168_source <= forecast_origin
        assert latest_rolling_source <= forecast_origin

        # Reconstruct features using only available history

        available_history = measured_history.loc[
            :forecast_origin
        ]

        reconstruction_index = (
            available_history.index.union(forecast_index)
        )

        origin_history = available_history.reindex(
            reconstruction_index
        )

        reconstructed = create_sarimax_exog(
            forecast_index
        )

        for column in measured_variables:

            for lag in [24, 168]:

                reconstructed[f"{column}_Lag_{lag}"] = (
                    origin_history[column]
                    .shift(lag)
                    .loc[forecast_index]
                )

            reconstructed[
                f"{column}_Rolling_Mean_24"
            ] = (
                origin_history[column]
                .shift(24)
                .rolling(24, min_periods=24)
                .mean()
                .loc[forecast_index]
            )

        reconstructed = reconstructed[
            operational_columns
        ]

        expected = operational_exog.loc[
            forecast_index
        ]

        assert np.allclose(
            reconstructed.to_numpy(),
            expected.to_numpy()
        )

        availability_records.append({
            "Partition": partition_name,
            "Forecast_Origin": forecast_origin,
            "Forecast_Start": forecast_index[0],
            "Forecast_End": forecast_index[-1],
            "Latest_Lag24_Source": latest_lag24_source,
            "Latest_Lag168_Source": latest_lag168_source,
            "Latest_Rolling_Source": latest_rolling_source,
            "Leakage_Free": True
        })

feature_availability_checks = pd.DataFrame(
    availability_records
)

# 10. Feature summary

feature_summary = pd.DataFrame({
    "Feature_Group": (
        ["Calendar"] * len(calendar_columns)
        + ["Historical_Lag"] * len(lagged_columns)
        + ["Historical_Rolling"] * len(rolling_columns)
    ),
    "Feature": operational_columns,
    "Available_At_Forecast_Origin": True
})

print("\nOPERATIONAL FEATURE SUMMARY")
display(feature_summary)

print("\nFEATURE GROUP COUNTS")

display(
    feature_summary["Feature_Group"]
    .value_counts()
    .to_frame("Count")
)

# 11. Dataset integrity checks

assert sarimax_matched_train.index.equals(
    operational_exog_train.index
)

assert operational_exog_test.index.equals(test.index)

assert conditional_exog_train.index.equals(
    operational_exog_train.index
)

assert calendar_matched_train.index.equals(
    operational_exog_train.index
)

for dataset in [
    operational_exog_train,
    operational_exog_test,
    conditional_exog_train,
    conditional_exog_test,
    calendar_matched_train,
    calendar_matched_test
]:

    assert not dataset.isna().any().any()
    assert np.isfinite(dataset.to_numpy()).all()

assert feature_availability_checks[
    "Leakage_Free"
].all()

# Check explanatory matrix rank

operational_rank = np.linalg.matrix_rank(
    operational_exog_train.to_numpy()
)

conditional_rank = np.linalg.matrix_rank(
    conditional_exog_train.to_numpy()
)

assert operational_rank == operational_exog_train.shape[1]
assert conditional_rank == conditional_exog_train.shape[1]

# 12. Display dataset dimensions

feature_dataset_summary = pd.DataFrame([
    {
        "Specification": "Calendar_Only",
        "Training_Rows": len(calendar_matched_train),
        "Test_Rows": len(calendar_matched_test),
        "Features": calendar_matched_train.shape[1],
        "Operational": True
    },
    {
        "Specification": "Calendar_Historical_Measured",
        "Training_Rows": len(operational_exog_train),
        "Test_Rows": len(operational_exog_test),
        "Features": operational_exog_train.shape[1],
        "Operational": True
    },
    {
        "Specification": "Calendar_Contemporaneous_Measured",
        "Training_Rows": len(conditional_exog_train),
        "Test_Rows": len(conditional_exog_test),
        "Features": conditional_exog_train.shape[1],
        "Operational": False
    }
])

print("\nMODEL FEATURE DATASETS")
display(feature_dataset_summary)

print("\nFORECAST-ORIGIN AVAILABILITY CHECKS")
display(feature_availability_checks.head(3))
display(feature_availability_checks.tail(3))

print("\nOPERATIONAL FEATURE SAMPLE")
display(operational_exog_train.head(5).round(4))

# 13. Save prepared datasets

sarimax_feature_datasets = {
    "target_train": sarimax_matched_train,
    "target_development": sarimax_matched_development,
    "target_validation": sarimax_matched_validation,
    "target_test": test,
    "calendar_train": calendar_matched_train,
    "calendar_test": calendar_matched_test,
    "calendar_development": calendar_matched_development,
    "calendar_validation": calendar_matched_validation,
    "operational_train": operational_exog_train,
    "operational_test": operational_exog_test,
    "operational_development": operational_exog_development,
    "operational_validation": operational_exog_validation,
    "conditional_train": conditional_exog_train,
    "conditional_test": conditional_exog_test,
    "conditional_development": conditional_exog_development,
    "conditional_validation": conditional_exog_validation
}

pd.to_pickle(
    sarimax_feature_datasets,
    DATA_DIR / "sarimax_feature_datasets.pkl"
)

feature_summary.to_csv(
    OUTPUT_DIR / "sarimax_feature_summary.csv",
    index=False
)

feature_dataset_summary.to_csv(
    OUTPUT_DIR / "sarimax_feature_dataset_summary.csv",
    index=False
)

feature_availability_checks.to_csv(
    OUTPUT_DIR / "sarimax_feature_availability_checks.csv",
    index=False
)

operational_exog_train.to_pickle(
    DATA_DIR / "sarimax_operational_exog_train.pkl"
)

operational_exog_test.to_pickle(
    DATA_DIR / "sarimax_operational_exog_test.pkl"
)

# 14. Final verification

print("\n" + "=" * 70)
print("FINAL FEATURE ENGINEERING VERIFICATION")
print("=" * 70)

print("Calendar features:", len(calendar_columns))
print("Historical lag features:", len(lagged_columns))
print("Historical rolling features:", len(rolling_columns))

print("Total operational features:", len(operational_columns))

print("Conditional features:",
      conditional_exog_train.shape[1])

print("Initial training observations removed:",
      len(train_clean) - len(sarimax_matched_train))

print("Matched training observations:",
      len(sarimax_matched_train))

print("Development observations:",
      len(sarimax_matched_development))

print("Validation observations:",
      len(sarimax_matched_validation))

print("Test observations:", len(test))

print("Operational matrix rank:", operational_rank)
print("Conditional matrix rank:", conditional_rank)

print("Forecast origins checked:",
      len(feature_availability_checks))

print("All operational origins leakage-free:",
      feature_availability_checks["Leakage_Free"].all())

print("Operational missing values:",
      operational_exog.isna().sum().sum())

print("Models fitted: 0")

print("\nFeature datasets saved to Google Drive.")
print("STEP 53.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 170 (zero-based) =====
# Step 54.2 - Matched SARIMAX estimation and rolling validation

import gc
import time
import warnings
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

step54_start = time.time()

print("=" * 70)
print("MATCHED SARIMAX ESTIMATION AND VALIDATION")
print("=" * 70)

# 1. Common model configuration

MEASURED_SARIMAX_ORDER = (2, 0, 1)
MEASURED_SARIMAX_SEASONAL_ORDER = (1, 1, 1, 24)

ESTIMATION_HOURS = 2160
VALIDATION_HOURS = 336
FORECAST_HORIZON = 24
MAX_ITER = 150

matched_search_target = (
    sarimax_matched_development
    .iloc[-ESTIMATION_HOURS:]
    .copy()
)

matched_validation_target = (
    sarimax_matched_validation.copy()
)

assert len(matched_search_target) == ESTIMATION_HOURS
assert len(matched_validation_target) == VALIDATION_HOURS

assert (
    matched_search_target.index.max()
    + pd.Timedelta(hours=1)
    == matched_validation_target.index.min()
)

print("SARIMA order:", MEASURED_SARIMAX_ORDER)
print("Seasonal order:", MEASURED_SARIMAX_SEASONAL_ORDER)
print("Estimation observations:", len(matched_search_target))
print("Estimation start:", matched_search_target.index.min())
print("Estimation end:", matched_search_target.index.max())
print("Validation observations:", len(matched_validation_target))
print("Validation start:", matched_validation_target.index.min())
print("Validation end:", matched_validation_target.index.max())
print("Maximum iterations:", MAX_ITER)

# 2. Define matched model specifications

matched_specifications = {
    "SARIMA_Matched": {
        "Development": None,
        "Validation": None,
        "Operational": True
    },

    "SARIMAX_Calendar_Matched": {
        "Development": calendar_matched_development,
        "Validation": calendar_matched_validation,
        "Operational": True
    },

    "SARIMAX_Historical_Measured": {
        "Development": operational_exog_development,
        "Validation": operational_exog_validation,
        "Operational": True
    },

    "SARIMAX_Conditional_Measured": {
        "Development": conditional_exog_development,
        "Validation": conditional_exog_validation,
        "Operational": False
    }
}

# 3. Prepare standardised explanatory variables

matched_scalers = {}
matched_estimation_exog = {}
matched_validation_exog = {}

for name, specification in matched_specifications.items():

    if specification["Development"] is None:

        matched_scalers[name] = None
        matched_estimation_exog[name] = None
        matched_validation_exog[name] = None

        continue

    X_estimation = specification["Development"].loc[
        matched_search_target.index
    ].copy()

    X_validation = specification["Validation"].loc[
        matched_validation_target.index
    ].copy()

    scaler = StandardScaler()

    X_estimation_scaled = pd.DataFrame(
        scaler.fit_transform(X_estimation),
        index=X_estimation.index,
        columns=X_estimation.columns
    )

    X_validation_scaled = pd.DataFrame(
        scaler.transform(X_validation),
        index=X_validation.index,
        columns=X_validation.columns
    )

    assert X_estimation_scaled.index.equals(
        matched_search_target.index
    )

    assert X_validation_scaled.index.equals(
        matched_validation_target.index
    )

    assert np.isfinite(
        X_estimation_scaled.to_numpy()
    ).all()

    assert np.isfinite(
        X_validation_scaled.to_numpy()
    ).all()

    matched_scalers[name] = scaler
    matched_estimation_exog[name] = X_estimation_scaled
    matched_validation_exog[name] = X_validation_scaled

print("\nExplanatory variables standardised successfully.")
print("Scaler fitted using estimation observations only.")

# 4. Initialise result containers

matched_validation_fits = {}
matched_validation_predictions = {}
matched_estimation_records = []
matched_validation_records = []
matched_daily_validation_records = []

matched_validation_forecasts = pd.DataFrame({
    "Actual": matched_validation_target
})

# 5. Estimate and validate each specification

for model_number, (name, specification) in enumerate(
    matched_specifications.items(), start=1
):

    model_start = time.time()

    print("\n" + "=" * 70)
    print(f"MODEL {model_number}/4: {name}")
    print("=" * 70)

    X_train = matched_estimation_exog[name]
    X_valid = matched_validation_exog[name]

    number_features = (
        0 if X_train is None else X_train.shape[1]
    )

    print("Explanatory features:", number_features)
    print("Operational forecast:", specification["Operational"])

    try:

        # 5a. Estimate model parameters

        with warnings.catch_warnings(record=True) as captured:

            warnings.simplefilter("always")

            model = SARIMAX(
                matched_search_target,
                exog=X_train,
                order=MEASURED_SARIMAX_ORDER,
                seasonal_order=MEASURED_SARIMAX_SEASONAL_ORDER,
                trend="n",
                enforce_stationarity=True,
                enforce_invertibility=True
            )

            fitted = model.fit(
                disp=False,
                maxiter=MAX_ITER,
                low_memory=False
            )

        fit_seconds = time.time() - model_start

        converged = bool(
            fitted.mle_retvals.get("converged", False)
        )

        ar_roots = np.abs(fitted.arroots)
        ma_roots = np.abs(fitted.maroots)

        min_ar_root = (
            float(ar_roots.min())
            if len(ar_roots) else np.inf
        )

        min_ma_root = (
            float(ma_roots.min())
            if len(ma_roots) else np.inf
        )

        stable = bool(
            np.isfinite(fitted.aic)
            and np.isfinite(fitted.bic)
            and np.isfinite(fitted.llf)
            and np.isfinite(fitted.params).all()
            and min_ar_root > 1
            and min_ma_root > 1
        )

        eligible = converged and stable

        matched_estimation_records.append({
            "Model": name,
            "Features": number_features,
            "Operational": specification["Operational"],
            "AIC": fitted.aic,
            "BIC": fitted.bic,
            "Log_Likelihood": fitted.llf,
            "Parameters": len(fitted.params),
            "Converged": converged,
            "Stable": stable,
            "Eligible": eligible,
            "Min_AR_Root": min_ar_root,
            "Min_MA_Root": min_ma_root,
            "Warning_Count": len(captured),
            "Warnings": " | ".join(
                str(w.message) for w in captured
            ),
            "Fit_Seconds": fit_seconds
        })

        print(f"AIC: {fitted.aic:.4f}")
        print(f"BIC: {fitted.bic:.4f}")
        print("Converged:", converged)
        print("Stable:", stable)
        print("Eligible:", eligible)
        print("Warnings:", len(captured))
        print(f"Estimation time: {fit_seconds:.2f} seconds")

        # Save fitted model immediately

        fitted.save(
            str(MODEL_DIR / f"{name}_validation_fit.pkl")
        )

        matched_validation_fits[name] = fitted

        if not eligible:

            print(
                "WARNING: Model is not eligible for "
                "final selection."
            )

        # 5b. Rolling 24-hour validation

        validation_start_time = time.time()

        state = fitted

        prediction_blocks = []
        lower_blocks = []
        upper_blocks = []

        for start in range(
            0, VALIDATION_HOURS, FORECAST_HORIZON
        ):

            end = start + FORECAST_HORIZON

            actual_block = (
                matched_validation_target.iloc[start:end]
            )

            X_block = (
                None if X_valid is None
                else X_valid.iloc[start:end]
            )

            # Forecast before revealing actual target values

            if X_block is None:

                prediction = state.get_forecast(
                    steps=FORECAST_HORIZON
                )

            else:

                prediction = state.get_forecast(
                    steps=FORECAST_HORIZON,
                    exog=X_block
                )

            predicted_mean = prediction.predicted_mean
            intervals = prediction.conf_int(alpha=0.05)

            assert predicted_mean.index.equals(
                actual_block.index
            )

            assert np.isfinite(predicted_mean).all()
            assert np.isfinite(intervals.to_numpy()).all()

            prediction_blocks.append(predicted_mean)

            lower_blocks.append(intervals.iloc[:, 0])
            upper_blocks.append(intervals.iloc[:, 1])

            daily_metrics = evaluate_forecast(
                actual_block,
                predicted_mean
            )

            matched_daily_validation_records.append({
                "Model": name,
                "Forecast_Origin": (
                    actual_block.index[0]
                    - pd.Timedelta(hours=1)
                ),
                "Forecast_Date": (
                    actual_block.index[0].date()
                ),
                **daily_metrics
            })

            print(
                f"Day {start // 24 + 1:02d}/14 | "
                f"RMSE: {daily_metrics['RMSE']:.4f}"
            )

            # Update state after observing the completed day
            # Model parameters remain fixed

            if end < VALIDATION_HOURS:

                if X_block is None:

                    state = state.extend(actual_block)

                else:

                    state = state.extend(
                        actual_block,
                        exog=X_block
                    )

        # 5c. Combine validation predictions

        validation_forecast = pd.concat(prediction_blocks)
        validation_lower = pd.concat(lower_blocks)
        validation_upper = pd.concat(upper_blocks)

        assert validation_forecast.index.equals(
            matched_validation_target.index
        )

        assert len(validation_forecast) == VALIDATION_HOURS
        assert not validation_forecast.isna().any()

        validation_metrics = evaluate_forecast(
            matched_validation_target,
            validation_forecast
        )

        covered = (
            (matched_validation_target >= validation_lower)
            & (matched_validation_target <= validation_upper)
        )

        interval_width = (
            validation_upper - validation_lower
        )

        validation_seconds = (
            time.time() - validation_start_time
        )

        matched_validation_records.append({
            "Model": name,
            "Operational": specification["Operational"],
            "Eligible": eligible,
            **validation_metrics,
            "Coverage_95_Percentage": covered.mean() * 100,
            "Mean_Interval_Width": interval_width.mean(),
            "Negative_Forecasts": (
                validation_forecast < 0
            ).sum(),
            "Validation_Seconds": validation_seconds
        })

        matched_validation_predictions[name] = pd.DataFrame({
            "Actual": matched_validation_target,
            "Forecast": validation_forecast,
            "Lower_95": validation_lower,
            "Upper_95": validation_upper
        })

        matched_validation_forecasts[name] = (
            validation_forecast
        )

        print("\nVALIDATION RESULTS")

        for metric, value in validation_metrics.items():
            print(f"{metric}: {value:.4f}")

        print(f"95% coverage: {covered.mean() * 100:.2f}%")
        print(f"Mean interval width: {interval_width.mean():.4f}")
        print(f"Validation time: {validation_seconds:.2f}s")

        # Save predictions after each model

        matched_validation_predictions[name].to_csv(
            OUTPUT_DIR / f"{name}_validation_forecasts.csv"
        )

        del state
        gc.collect()

    except Exception as error:

        print(f"MODEL FAILED: {name}")
        print(str(error))

        raise

# 6. Consolidate model comparison tables

matched_estimation_results = (
    pd.DataFrame(matched_estimation_records)
    .set_index("Model")
)

matched_validation_results = (
    pd.DataFrame(matched_validation_records)
    .set_index("Model")
)

matched_daily_validation_results = pd.DataFrame(
    matched_daily_validation_records
)

print("\n" + "=" * 70)
print("MATCHED ESTIMATION COMPARISON")
print("=" * 70)

display(
    matched_estimation_results[[
        "Features",
        "Operational",
        "AIC",
        "BIC",
        "Converged",
        "Stable",
        "Eligible",
        "Fit_Seconds"
    ]].round(4)
)

# 7. Separate operational and conditional results

matched_operational_results = (
    matched_validation_results.loc[
        matched_validation_results["Operational"]
    ]
    .sort_values("RMSE")
)

matched_conditional_results = (
    matched_validation_results.loc[
        ~matched_validation_results["Operational"]
    ]
)

print("\nOPERATIONAL VALIDATION COMPARISON")
display(matched_operational_results.round(4))

print("\nCONDITIONAL VALIDATION RESULTS")
display(matched_conditional_results.round(4))

# 8. Quantify incremental improvement

reference_rmse = matched_validation_results.loc[
    "SARIMA_Matched", "RMSE"
]

calendar_rmse = matched_validation_results.loc[
    "SARIMAX_Calendar_Matched", "RMSE"
]

historical_rmse = matched_validation_results.loc[
    "SARIMAX_Historical_Measured", "RMSE"
]

conditional_rmse = matched_validation_results.loc[
    "SARIMAX_Conditional_Measured", "RMSE"
]

matched_improvement_summary = pd.DataFrame([
    {
        "Comparison": "Calendar vs SARIMA",
        "RMSE_Reduction_Percentage": (
            100 * (reference_rmse - calendar_rmse)
            / reference_rmse
        )
    },
    {
        "Comparison": "Historical measured vs SARIMA",
        "RMSE_Reduction_Percentage": (
            100 * (reference_rmse - historical_rmse)
            / reference_rmse
        )
    },
    {
        "Comparison": "Historical measured vs Calendar",
        "RMSE_Reduction_Percentage": (
            100 * (calendar_rmse - historical_rmse)
            / calendar_rmse
        )
    },
    {
        "Comparison": "Conditional measured vs Calendar",
        "RMSE_Reduction_Percentage": (
            100 * (calendar_rmse - conditional_rmse)
            / calendar_rmse
        )
    }
])

print("\nINCREMENTAL RMSE IMPROVEMENT")
display(matched_improvement_summary.round(4))

# 9. Select best eligible operational specification

eligible_operational = matched_operational_results.loc[
    matched_operational_results["Eligible"]
]

assert not eligible_operational.empty

best_operational_sarimax = (
    eligible_operational["RMSE"].idxmin()
)

print("\nBEST ELIGIBLE OPERATIONAL SPECIFICATION")
print("Model:", best_operational_sarimax)

print(
    "Validation RMSE:",
    round(
        eligible_operational.loc[
            best_operational_sarimax, "RMSE"
        ],
        4
    )
)

print("Conditional model excluded from operational selection.")

# 10. Save all validation results

matched_estimation_results.to_csv(
    OUTPUT_DIR / "measured_sarimax_estimation_results.csv"
)

matched_validation_results.to_csv(
    OUTPUT_DIR / "measured_sarimax_validation_results.csv"
)

matched_daily_validation_results.to_csv(
    OUTPUT_DIR / "measured_sarimax_daily_validation.csv",
    index=False
)

matched_validation_forecasts.to_csv(
    OUTPUT_DIR / "measured_sarimax_validation_forecasts.csv"
)

matched_improvement_summary.to_csv(
    OUTPUT_DIR / "measured_sarimax_validation_improvement.csv",
    index=False
)

pd.to_pickle(
    matched_scalers,
    MODEL_DIR / "measured_sarimax_validation_scalers.pkl"
)

pd.to_pickle(
    matched_validation_predictions,
    OUTPUT_DIR / "measured_sarimax_validation_predictions.pkl"
)

# 11. Final verification

print("\n" + "=" * 70)
print("FINAL VALIDATION VERIFICATION")
print("=" * 70)

print("Models estimated:", len(matched_estimation_results))

print(
    "Converged models:",
    matched_estimation_results["Converged"].sum()
)

print(
    "Eligible models:",
    matched_estimation_results["Eligible"].sum()
)

print("Operational specifications:", len(matched_operational_results))
print("Conditional specifications:", len(matched_conditional_results))

print("Validation observations:", len(matched_validation_target))
print("Forecast origins per model:", VALIDATION_HOURS // 24)

print(
    "Total forecast origins:",
    len(matched_daily_validation_results)
)

print(
    "Missing validation predictions:",
    matched_validation_forecasts.isna().sum().sum()
)

print("Test data used for model estimation: No")
print("Test data used for model selection: No")
print("Parameters refitted during validation: No")
print("Conditional model included in operational ranking: No")

print(
    f"Total execution time: "
    f"{(time.time() - step54_start) / 60:.2f} minutes"
)

print("\nModels and validation results saved to Google Drive.")
print("STEP 54.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 173 (zero-based) =====
# Prepare model references for subsequent estimation checks
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

model_names = list(matched_validation_fits.keys())

# ===== Notebook cell 174 (zero-based) =====
# Check availability of previously fitted full-training models

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

print("=" * 70)
print("FULL-TRAINING MODEL AVAILABILITY CHECK")
print("=" * 70)

expected_observations = len(sarimax_matched_train)
verification_records = []

for name in model_names:

    model_path = MODEL_DIR / f"{name}_final_fit.pkl"

    record = {
        "Model": name,
        "Saved": model_path.exists(),
        "Training_Observations": None,
        "Converged": None,
        "AIC": None,
        "Status": "Not available"
    }

    if model_path.exists():

        try:
            fitted = SARIMAXResults.load(str(model_path))

            converged = bool(
                fitted.mle_retvals.get("converged", False)
            )

            stable = bool(
                np.isfinite(fitted.params).all()
                and np.isfinite(fitted.aic)
                and np.all(np.abs(fitted.arroots) > 1)
                and np.all(np.abs(fitted.maroots) > 1)
            )

            record.update({
                "Training_Observations": fitted.nobs,
                "Converged": converged,
                "AIC": fitted.aic,
                "Status": (
                    "Available for verification"
                    if converged and stable
                    and fitted.nobs == expected_observations
                    else "Requires review"
                )
            })

            del fitted

        except Exception as error:
            record["Status"] = f"Loading error: {error}"

    verification_records.append(record)

model_availability = pd.DataFrame(
    verification_records
).set_index("Model")

display(model_availability)

print("\nExpected training observations:",
      expected_observations)

print("Saved model files:",
      model_availability["Saved"].sum())

print("Models available for verification:",
      (
          model_availability["Status"]
          == "Available for verification"
      ).sum())

print("New models fitted: 0")
print("Existing files modified: 0")

print("\nVERIFICATION COMPLETED.")
print("=" * 70)

# ===== Notebook cell 176 (zero-based) =====
# Step 55.2 - Efficient matched SARIMAX model preparation

import time
import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAXResults

step55_start = time.time()

print("=" * 70)
print("EFFICIENT MATCHED SARIMAX MODEL PREPARATION")
print("=" * 70)

# 1. Restore feature datasets

sarimax_feature_datasets = pd.read_pickle(
    DATA_DIR / "sarimax_feature_datasets.pkl"
)

sarimax_matched_train = (
    sarimax_feature_datasets["target_train"]
)

sarimax_matched_development = (
    sarimax_feature_datasets["target_development"]
)

sarimax_matched_validation = (
    sarimax_feature_datasets["target_validation"]
)

test = sarimax_feature_datasets["target_test"]

matched_search_target = (
    sarimax_matched_development.iloc[-2160:].copy()
)

assert len(matched_search_target) == 2160
assert len(sarimax_matched_validation) == 336
assert len(test) == 336

assert (
    matched_search_target.index.max()
    + pd.Timedelta(hours=1)
    == sarimax_matched_validation.index.min()
)

assert (
    sarimax_matched_validation.index.max()
    + pd.Timedelta(hours=1)
    == test.index.min()
)

# 2. Restore training-only scalers

matched_scalers = pd.read_pickle(
    MODEL_DIR / "measured_sarimax_validation_scalers.pkl"
)

matched_validation_results = pd.read_csv(
    OUTPUT_DIR / "measured_sarimax_validation_results.csv",
    index_col="Model"
)

# 3. Define matched specifications

efficient_specifications = {
    "SARIMA_Matched": {
        "Prefix": None,
        "Operational": True
    },

    "SARIMAX_Calendar_Matched": {
        "Prefix": "calendar",
        "Operational": True
    },

    "SARIMAX_Historical_Measured": {
        "Prefix": "operational",
        "Operational": True
    },

    "SARIMAX_Conditional_Measured": {
        "Prefix": "conditional",
        "Operational": False
    }
}

print("Parameter estimation observations: 2160")
print("Estimation start:", matched_search_target.index.min())
print("Estimation end:", matched_search_target.index.max())

print("State-update observations:",
      len(sarimax_matched_validation))

print("Test observations:", len(test))

# 4. Initialise result containers

efficient_matched_fits = {}
efficient_matched_states = {}
efficient_matched_test_exog = {}
efficient_matched_residuals = {}

efficient_estimation_records = []
efficient_coefficient_records = []

# 5. Restore and update each model

for name, specification in efficient_specifications.items():

    print("\n" + "=" * 70)
    print("MODEL:", name)
    print("=" * 70)

    fitted = SARIMAXResults.load(
        str(MODEL_DIR / f"{name}_validation_fit.pkl")
    )

    # Verify estimation sample and model orders

    assert fitted.nobs == 2160

    assert tuple(fitted.model.order) == (2, 0, 1)

    assert tuple(fitted.model.seasonal_order) == (
        1, 1, 1, 24
    )

    assert fitted.model.data.row_labels.equals(
        matched_search_target.index
    )

    np.testing.assert_allclose(
        np.asarray(fitted.model.endog).ravel(),
        matched_search_target.to_numpy()
    )

    converged = bool(
        fitted.mle_retvals.get("converged", False)
    )

    stable = bool(
        np.isfinite(fitted.params).all()
        and np.isfinite(fitted.aic)
        and np.isfinite(fitted.bic)
        and np.all(np.abs(fitted.arroots) > 1)
        and np.all(np.abs(fitted.maroots) > 1)
    )

    assert converged and stable

    prefix = specification["Prefix"]

    # 6. Prepare explanatory variables

    if prefix is None:

        X_validation = None
        X_test = None
        number_features = 0

        assert fitted.model.k_exog == 0

    else:

        scaler = matched_scalers[name]

        X_estimation_raw = (
            sarimax_feature_datasets[
                f"{prefix}_development"
            ].loc[matched_search_target.index]
        )

        X_validation_raw = (
            sarimax_feature_datasets[
                f"{prefix}_validation"
            ]
        )

        X_test_raw = (
            sarimax_feature_datasets[
                f"{prefix}_test"
            ]
        )

        X_estimation = pd.DataFrame(
            scaler.transform(X_estimation_raw),
            index=X_estimation_raw.index,
            columns=X_estimation_raw.columns
        )

        np.testing.assert_allclose(
            fitted.model.exog,
            X_estimation.to_numpy(),
            rtol=1e-8,
            atol=1e-10
        )

        X_validation = pd.DataFrame(
            scaler.transform(X_validation_raw),
            index=X_validation_raw.index,
            columns=X_validation_raw.columns
        )

        X_test = pd.DataFrame(
            scaler.transform(X_test_raw),
            index=X_test_raw.index,
            columns=X_test_raw.columns
        )

        assert X_validation.index.equals(
            sarimax_matched_validation.index
        )

        assert X_test.index.equals(test.index)

        assert np.isfinite(
            X_validation.to_numpy()
        ).all()

        assert np.isfinite(
            X_test.to_numpy()
        ).all()

        number_features = X_test.shape[1]

    # 7. Update model state without parameter refitting

    original_parameters = fitted.params.copy()

    if X_validation is None:

        updated_state = fitted.extend(
            sarimax_matched_validation
        )

    else:

        updated_state = fitted.extend(
            sarimax_matched_validation,
            exog=X_validation
        )

    np.testing.assert_allclose(
        original_parameters.to_numpy(),
        updated_state.params.to_numpy(),
        rtol=0,
        atol=0
    )

    assert (
        updated_state.model.data.row_labels.max()
        == sarimax_matched_validation.index.max()
    )

    # 8. Extract estimation residuals

    burn = max(
        int(fitted.loglikelihood_burn),
        48
    )

    residuals = pd.Series(
        np.asarray(fitted.resid),
        index=matched_search_target.index,
        name=name
    ).iloc[burn:].dropna()

    assert np.isfinite(residuals.to_numpy()).all()

    # 9. Extract coefficient estimates

    coefficients = pd.DataFrame({
        "Model": name,
        "Parameter": fitted.params.index,
        "Coefficient": fitted.params.to_numpy(),
        "Standard_Error": np.asarray(fitted.bse),
        "P_Value": np.asarray(fitted.pvalues)
    })

    explanatory_names = (
        [] if X_test is None else list(X_test.columns)
    )

    coefficients["Parameter_Type"] = np.where(
        coefficients["Parameter"].isin(explanatory_names),
        "Explanatory",
        "Statistical"
    )

    valid_inference = (
        np.isfinite(coefficients["Standard_Error"])
        & (coefficients["Standard_Error"] > 0)
        & np.isfinite(coefficients["P_Value"])
    )

    coefficients["Inference_Status"] = np.where(
        ~valid_inference,
        "Undetermined",
        np.where(
            coefficients["P_Value"] < 0.05,
            "Significant",
            "Not significant"
        )
    )

    efficient_coefficient_records.append(coefficients)

    # 10. Store model objects and statistics

    efficient_matched_fits[name] = fitted
    efficient_matched_states[name] = updated_state
    efficient_matched_test_exog[name] = X_test
    efficient_matched_residuals[name] = residuals

    efficient_estimation_records.append({
        "Model": name,
        "Operational": specification["Operational"],
        "Estimation_Observations": fitted.nobs,
        "State_Update_Observations": len(
            sarimax_matched_validation
        ),
        "Features": number_features,
        "Parameters": len(fitted.params),
        "AIC": fitted.aic,
        "BIC": fitted.bic,
        "Converged": converged,
        "Stable": stable,
        "Residual_Mean": residuals.mean(),
        "Residual_Std": residuals.std(),
        "Validation_RMSE": matched_validation_results.loc[
            name, "RMSE"
        ]
    })

    # Save updated states under separate filenames

    updated_state.save(
        str(MODEL_DIR / f"{name}_efficient_test_state.pkl")
    )

    print("Estimation observations:", fitted.nobs)
    print("Explanatory features:", number_features)
    print("Operational model:", specification["Operational"])
    print("Converged:", converged)
    print("Stable:", stable)
    print(f"AIC: {fitted.aic:.4f}")
    print(f"BIC: {fitted.bic:.4f}")
    print(f"Residual standard deviation: {residuals.std():.6f}")

    print("State updated through:",
          updated_state.model.data.row_labels.max())

    print("Parameters unchanged: Yes")
    print("Updated state saved successfully.")

# 11. Consolidate results

efficient_estimation_results = pd.DataFrame(
    efficient_estimation_records
).set_index("Model")

efficient_coefficients = pd.concat(
    efficient_coefficient_records,
    ignore_index=True
)

print("\n" + "=" * 70)
print("MATCHED MODEL PREPARATION SUMMARY")
print("=" * 70)

display(efficient_estimation_results.round(4))

# 12. Save consolidated outputs

efficient_estimation_results.to_csv(
    OUTPUT_DIR / "efficient_sarimax_estimation_results.csv"
)

efficient_coefficients.to_csv(
    OUTPUT_DIR / "efficient_sarimax_coefficients.csv",
    index=False
)

pd.to_pickle(
    efficient_matched_residuals,
    OUTPUT_DIR / "efficient_sarimax_residuals.pkl"
)

pd.to_pickle(
    efficient_matched_test_exog,
    DATA_DIR / "efficient_sarimax_test_exog.pkl"
)

# 13. Final verification

print("\n" + "=" * 70)
print("FINAL PREPARATION VERIFICATION")
print("=" * 70)

print("Models restored:", len(efficient_matched_fits))
print("Models updated:", len(efficient_matched_states))

print("Converged models:",
      efficient_estimation_results["Converged"].sum())

print("Stable models:",
      efficient_estimation_results["Stable"].sum())

print("Parameter estimation observations per model: 2160")
print("Additional state-update observations per model: 336")
print("Total observations processed per model: 2496")

print("New parameter estimations: 0")
print("Parameters changed during state update: No")
print("Test observations used for fitting: 0")
print("Test forecasts generated: 0")
print("Existing full-training models overwritten: No")

print(
    f"Total execution time: "
    f"{time.time() - step55_start:.2f} seconds"
)

print("\nSTEP 55.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 179 (zero-based) =====
# Step 56.2 - Matched SARIMAX residual diagnostics

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import jarque_bera, skew, kurtosis, norm
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox

step56_start = time.time()

print("=" * 70)
print("MATCHED SARIMAX RESIDUAL DIAGNOSTICS")
print("=" * 70)

# 1. Load saved residuals and estimation results

efficient_matched_residuals = pd.read_pickle(
    OUTPUT_DIR / "efficient_sarimax_residuals.pkl"
)

efficient_estimation_results = pd.read_csv(
    OUTPUT_DIR / "efficient_sarimax_estimation_results.csv",
    index_col="Model"
)

model_labels = {
    "SARIMA_Matched": "SARIMA",
    "SARIMAX_Calendar_Matched": "Calendar SARIMAX",
    "SARIMAX_Historical_Measured": "Historical Measured SARIMAX",
    "SARIMAX_Conditional_Measured": "Conditional SARIMAX"
}

assert len(efficient_matched_residuals) == 4

# 2. Initialise diagnostic containers

residual_summary_records = []
ljung_box_records = []
residual_acf_records = []

diagnostic_lags = [12, 24, 48, 168, 336]
acf_selected_lags = [1, 2, 12, 24, 48, 72, 168, 336]

efficient_residual_acf_values = {}

reference_index = efficient_matched_residuals[
    "SARIMA_Matched"
].index

# 3. Calculate residual diagnostics

for name, residuals in efficient_matched_residuals.items():

    residuals = residuals.dropna()

    assert residuals.index.equals(reference_index)
    assert np.isfinite(residuals.to_numpy()).all()
    assert len(residuals) > 336

    operational = bool(
        efficient_estimation_results.loc[name, "Operational"]
    )

    jb_statistic, jb_pvalue = jarque_bera(residuals)

    residual_summary_records.append({
        "Model": name,
        "Operational": operational,
        "Observations": len(residuals),
        "Mean": residuals.mean(),
        "Median": residuals.median(),
        "Std": residuals.std(),
        "Minimum": residuals.min(),
        "Maximum": residuals.max(),
        "Skewness": skew(residuals, bias=False),
        "Excess_Kurtosis": kurtosis(
            residuals, fisher=True, bias=False
        ),
        "Jarque_Bera_Statistic": jb_statistic,
        "Jarque_Bera_P_Value": jb_pvalue,
        "Normality_Rejected": jb_pvalue < 0.05
    })

    # Adjust for ARMA degrees of freedom: p + q + P + Q = 5

    lb_results = acorr_ljungbox(
        residuals,
        lags=diagnostic_lags,
        model_df=5,
        return_df=True
    )

    for lag, row in lb_results.iterrows():

        ljung_box_records.append({
            "Model": name,
            "Operational": operational,
            "Lag": lag,
            "LB_Statistic": row["lb_stat"],
            "P_Value": row["lb_pvalue"],
            "Autocorrelation_Rejected_Null": (
                row["lb_pvalue"] < 0.05
            )
        })

    # Examine residual autocorrelation

    acf_values = acf(
        residuals,
        nlags=336,
        fft=True
    )

    efficient_residual_acf_values[name] = acf_values

    confidence_bound = 1.96 / np.sqrt(len(residuals))

    for lag in acf_selected_lags:

        residual_acf_records.append({
            "Model": name,
            "Operational": operational,
            "Lag": lag,
            "ACF": acf_values[lag],
            "Approximate_95_Bound": confidence_bound,
            "Outside_Approximate_Bound": (
                abs(acf_values[lag]) > confidence_bound
            )
        })

    print("\nMODEL:", model_labels[name])
    print("Operational:", operational)
    print("Residual observations:", len(residuals))
    print(f"Residual mean: {residuals.mean():.6f}")
    print(f"Residual standard deviation: {residuals.std():.6f}")
    print(f"Jarque-Bera p-value: {jb_pvalue:.6e}")
    print(f"Residual ACF at lag 24: {acf_values[24]:.6f}")
    print(f"Residual ACF at lag 168: {acf_values[168]:.6f}")
    print(f"Residual ACF at lag 336: {acf_values[336]:.6f}")

# 4. Consolidate diagnostic tables

efficient_residual_summary = pd.DataFrame(
    residual_summary_records
).set_index("Model")

efficient_ljung_box = pd.DataFrame(
    ljung_box_records
)

efficient_residual_acf = pd.DataFrame(
    residual_acf_records
)

print("\n" + "=" * 70)
print("RESIDUAL DISTRIBUTION SUMMARY")
print("=" * 70)

display(efficient_residual_summary.round(6))

print("\nLJUNG-BOX TEST RESULTS")

display(
    efficient_ljung_box.pivot(
        index="Model",
        columns="Lag",
        values="P_Value"
    ).style.format("{:.4e}")
)

print("\nRESIDUAL AUTOCORRELATION COMPARISON")

display(
    efficient_residual_acf.pivot(
        index="Model",
        columns="Lag",
        values="ACF"
    ).round(6)
)

# 5. Compare residual variability against matched SARIMA

reference_std = efficient_residual_summary.loc[
    "SARIMA_Matched", "Std"
]

efficient_residual_comparison = (
    efficient_residual_summary[
        ["Operational", "Std", "Skewness", "Excess_Kurtosis"]
    ].copy()
)

efficient_residual_comparison[
    "Residual_Std_Reduction_Percentage"
] = (
    100 * (
        reference_std
        - efficient_residual_comparison["Std"]
    ) / reference_std
)

for lag in [24, 168, 336]:

    efficient_residual_comparison[f"ACF_Lag_{lag}"] = [
        efficient_residual_acf_values[name][lag]
        for name in efficient_residual_comparison.index
    ]

print("\nOPERATIONAL RESIDUAL COMPARISON")

display(
    efficient_residual_comparison.loc[
        efficient_residual_comparison["Operational"]
    ].round(6)
)

print("\nCONDITIONAL RESIDUAL COMPARISON")

display(
    efficient_residual_comparison.loc[
        ~efficient_residual_comparison["Operational"]
    ].round(6)
)

# 6. Plot residual diagnostics for each model

fig, axes = plt.subplots(
    4, 3,
    figsize=(19, 17)
)

for i, (name, residuals) in enumerate(
    efficient_matched_residuals.items()
):

    label = model_labels[name]

    if name == "SARIMAX_Conditional_Measured":
        label += " (Conditional only)"

    # Residual time series

    axes[i, 0].plot(
        residuals.index,
        residuals,
        linewidth=0.6,
        color="steelblue"
    )

    axes[i, 0].axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=0.8
    )

    axes[i, 0].set_title(
        f"{label}\nResidual Time Series"
    )

    axes[i, 0].set_ylabel("Residual (kW)")
    axes[i, 0].tick_params(axis="x", rotation=30)

    # Residual distribution and fitted normal density

    axes[i, 1].hist(
        residuals,
        bins=50,
        density=True,
        alpha=0.7,
        color="steelblue",
        edgecolor="white"
    )

    x = np.linspace(
        residuals.min(),
        residuals.max(),
        300
    )

    axes[i, 1].plot(
        x,
        norm.pdf(
            x,
            loc=residuals.mean(),
            scale=residuals.std()
        ),
        color="darkred",
        linewidth=1.8,
        label="Fitted normal density"
    )

    axes[i, 1].set_title("Residual Distribution")
    axes[i, 1].set_xlabel("Residual (kW)")
    axes[i, 1].set_ylabel("Density")
    axes[i, 1].legend(fontsize=8)

    # Residual autocorrelation

    acf_values = efficient_residual_acf_values[name]

    lags = np.arange(1, 337)
    confidence_bound = 1.96 / np.sqrt(len(residuals))

    axes[i, 2].vlines(
        lags,
        0,
        acf_values[1:],
        color="steelblue",
        linewidth=0.8
    )

    axes[i, 2].axhline(
        0,
        color="black",
        linewidth=0.7
    )

    axes[i, 2].axhspan(
        -confidence_bound,
        confidence_bound,
        color="steelblue",
        alpha=0.15
    )

    # Highlight daily and weekly seasonal lags

    for seasonal_lag in [24, 168, 336]:

        axes[i, 2].axvline(
            seasonal_lag,
            color="darkred",
            linestyle="--",
            linewidth=0.8,
            alpha=0.7
        )

    axes[i, 2].set_title("Residual ACF")
    axes[i, 2].set_xlabel("Lag (hours)")
    axes[i, 2].set_ylabel("Autocorrelation")

    axes[i, 2].set_xticks(
        [0, 24, 72, 168, 240, 336]
    )

    for ax in axes[i]:
        ax.grid(alpha=0.2)

fig.suptitle(
    "Matched SARIMA and SARIMAX Residual Diagnostics\n"
    "Common 2,160-Hour Estimation Window",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

plt.savefig(
    FIGURE_DIR / "efficient_sarimax_residual_diagnostics.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 7. Save diagnostic outputs

efficient_residual_summary.to_csv(
    OUTPUT_DIR / "efficient_sarimax_residual_summary.csv"
)

efficient_ljung_box.to_csv(
    OUTPUT_DIR / "efficient_sarimax_ljung_box.csv",
    index=False
)

efficient_residual_acf.to_csv(
    OUTPUT_DIR / "efficient_sarimax_residual_acf.csv",
    index=False
)

efficient_residual_comparison.to_csv(
    OUTPUT_DIR / "efficient_sarimax_residual_comparison.csv"
)

# 8. Final verification

print("\n" + "=" * 70)
print("FINAL DIAGNOSTIC VERIFICATION")
print("=" * 70)

print("Models analysed:", len(efficient_residual_summary))

print("Residual observations per model:",
      len(reference_index))

print("Ljung-Box tests:", len(efficient_ljung_box))

print("Selected ACF comparisons:",
      len(efficient_residual_acf))

print("Models rejecting residual normality:",
      efficient_residual_summary["Normality_Rejected"].sum())

print("Missing residual values:",
      sum(
          residuals.isna().sum()
          for residuals in efficient_matched_residuals.values()
      ))

print("Residual timestamps aligned: Yes")
print("New models fitted: 0")
print("Test observations used: 0")
print("Diagnostic tables saved: 4")
print("Diagnostic figures saved: 1")

print(
    f"Total execution time: "
    f"{time.time() - step56_start:.2f} seconds"
)

print("\nSTEP 56.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 182 (zero-based) =====
# Restore the forecasting configuration

FORECAST_HORIZON = 24
TEST_DAYS = 14
TEST_HOURS = FORECAST_HORIZON * TEST_DAYS

print("Forecast horizon:", FORECAST_HORIZON)
print("Test days:", TEST_DAYS)
print("Test hours:", TEST_HOURS)

print("Evaluation function available:",
      callable(globals().get("evaluate_forecast")))

# ===== Notebook cell 183 (zero-based) =====
# Verify the shared forecast evaluation function

import numpy as np

# Use the common evaluation function from Section 2.5
assert callable(evaluate_forecast)

# Verify the existing Weekly Naive benchmark
benchmark_check = evaluate_forecast(
    test,
    forecast_results["Weekly_Naive"]
)

print("Shared evaluation function available.")

print("\nWeekly Naive benchmark verification:")

for metric, value in benchmark_check.items():
    print(f"{metric}: {value:.4f}")

# Verify consistency with the original benchmark results
expected_metrics = [0.5735, 0.8325, 70.0787, 47.0770]

assert np.allclose(
    list(benchmark_check.values()),
    expected_metrics,
    atol=0.0001,
    rtol=0
)

print("\nBenchmark consistency check: Passed")
print("All validation checks passed.")

# ===== Notebook cell 184 (zero-based) =====
# Verify shared forecasting configuration

import numpy as np

FORECAST_HORIZON = 24
TEST_DAYS = 14
TEST_HOURS = FORECAST_HORIZON * TEST_DAYS

# Use the common evaluation function from Section 2.5
assert callable(evaluate_forecast)

# Verify the forecasting configuration
assert TEST_HOURS == 336

# Check consistent treatment of zero denominators
assert np.isclose(
    evaluate_forecast([0, 1], [0, 2])["sMAPE (%)"],
    100 / 3
)

print("Forecast horizon:", FORECAST_HORIZON)
print("Test days:", TEST_DAYS)
print("Test hours:", TEST_HOURS)
print("Evaluation function available:", callable(evaluate_forecast))
print("Metric definition check: Passed")

# ===== Notebook cell 185 (zero-based) =====
# Step 57.2 - Rolling 24-hour matched SARIMAX test forecasting

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAXResults

step57_start = time.time()

print("=" * 70)
print("ROLLING 24-HOUR MATCHED SARIMAX TEST FORECASTING")
print("=" * 70)

# 1. Load saved datasets and model information

sarimax_feature_datasets = pd.read_pickle(
    DATA_DIR / "sarimax_feature_datasets.pkl"
)

test = sarimax_feature_datasets["target_test"].copy()

efficient_matched_test_exog = pd.read_pickle(
    DATA_DIR / "efficient_sarimax_test_exog.pkl"
)

efficient_estimation_results = pd.read_csv(
    OUTPUT_DIR / "efficient_sarimax_estimation_results.csv",
    index_col="Model"
)

forecast_results = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results = pd.read_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

assert len(test) == TEST_HOURS
assert test.index.is_unique
assert test.index.is_monotonic_increasing
assert test.notna().all()
assert forecast_results.index.equals(test.index)

np.testing.assert_allclose(
    forecast_results["Actual"].to_numpy(),
    test.to_numpy()
)

assert len(test) % FORECAST_HORIZON == 0

number_origins = len(test) // FORECAST_HORIZON

print("Test start:", test.index.min())
print("Test end:", test.index.max())
print("Test observations:", len(test))
print("Forecast horizon:", FORECAST_HORIZON)
print("Daily forecast origins per model:", number_origins)

# 2. Define model specifications

model_labels = {
    "SARIMA_Matched": "SARIMA",
    "SARIMAX_Calendar_Matched": "Calendar SARIMAX",
    "SARIMAX_Historical_Measured": "Historical Measured SARIMAX",
    "SARIMAX_Conditional_Measured": "Conditional SARIMAX"
}

operational_names = [
    "SARIMA_Matched",
    "SARIMAX_Calendar_Matched",
    "SARIMAX_Historical_Measured"
]

conditional_name = "SARIMAX_Conditional_Measured"

efficient_test_predictions = {}
efficient_test_intervals = {}
efficient_test_end_states = {}

efficient_test_records = []
efficient_daily_records = []
efficient_forecast_records = []

# 3. Generate rolling 24-hour forecasts

for name in model_labels:

    model_start = time.time()

    print("\n" + "=" * 70)
    print("MODEL:", model_labels[name])
    print("=" * 70)

    operational = name in operational_names

    state = SARIMAXResults.load(
        str(MODEL_DIR / f"{name}_efficient_test_state.pkl")
    )

    X_test = efficient_matched_test_exog[name]

    original_parameters = np.asarray(state.params).copy()

    assert (
        state.model.data.row_labels.max()
        + pd.Timedelta(hours=1)
        == test.index.min()
    )

    if X_test is not None:

        assert X_test.index.equals(test.index)
        assert np.isfinite(X_test.to_numpy()).all()

        assert list(X_test.columns) == list(
            state.model.exog_names
        )

    prediction_blocks = []
    interval_blocks = []

    for start in range(0, len(test), FORECAST_HORIZON):

        stop = start + FORECAST_HORIZON

        actual_block = test.iloc[start:stop]

        forecast_origin = (
            actual_block.index.min()
            - pd.Timedelta(hours=1)
        )

        assert (
            state.model.data.row_labels.max()
            == forecast_origin
        )

        X_block = (
            None if X_test is None
            else X_test.iloc[start:stop]
        )

        # Forecast before observing the next target block

        if X_block is None:

            prediction = state.get_forecast(
                steps=FORECAST_HORIZON
            )

        else:

            prediction = state.get_forecast(
                steps=FORECAST_HORIZON,
                exog=X_block
            )

        predicted_mean = prediction.predicted_mean
        confidence_intervals = prediction.conf_int(alpha=0.05)

        assert predicted_mean.index.equals(actual_block.index)
        assert confidence_intervals.index.equals(actual_block.index)

        lower = confidence_intervals.iloc[:, 0]
        upper = confidence_intervals.iloc[:, 1]

        assert np.isfinite(predicted_mean.to_numpy()).all()
        assert np.isfinite(confidence_intervals.to_numpy()).all()

        assert (lower <= predicted_mean).all()
        assert (upper >= predicted_mean).all()

        # Store forecasts and prediction intervals

        prediction_blocks.append(predicted_mean)

        interval_block = pd.DataFrame({
            "Actual": actual_block,
            "Forecast": predicted_mean,
            "Lower_95": lower,
            "Upper_95": upper
        })

        interval_block["Error"] = (
            actual_block - predicted_mean
        )

        interval_block["Covered"] = (
            (actual_block >= lower)
            & (actual_block <= upper)
        )

        interval_block["Interval_Width"] = upper - lower

        interval_block["Interval_Score"] = (
            interval_block["Interval_Width"]
            + 40 * np.maximum(lower - actual_block, 0)
            + 40 * np.maximum(actual_block - upper, 0)
        )

        interval_block["Horizon"] = np.arange(
            1, FORECAST_HORIZON + 1
        )

        interval_block["Forecast_Origin"] = forecast_origin

        interval_blocks.append(interval_block)

        daily_metrics = evaluate_forecast(
            actual_block,
            predicted_mean
        )

        efficient_daily_records.append({
            "Model": name,
            "Operational": operational,
            "Forecast_Origin": forecast_origin,
            "Forecast_Date": actual_block.index.min().date(),
            **daily_metrics,
            "Coverage (%)": 100 * interval_block["Covered"].mean(),
            "Mean_Interval_Width": interval_block["Interval_Width"].mean()
        })

        # Update the state after the actual observations become available

        if X_block is None:

            state = state.extend(actual_block)

        else:

            state = state.extend(
                actual_block,
                exog=X_block
            )

        # Ensure model parameters remain unchanged

        np.testing.assert_allclose(
            np.asarray(state.params),
            original_parameters,
            rtol=0,
            atol=0
        )

    # 4. Consolidate forecasts for the current model

    full_prediction = pd.concat(
        prediction_blocks
    ).rename(name)

    full_intervals = pd.concat(interval_blocks)

    assert full_prediction.index.equals(test.index)
    assert full_intervals.index.equals(test.index)
    assert len(full_prediction) == len(test)
    assert full_prediction.notna().all()

    metrics = evaluate_forecast(test, full_prediction)

    coverage = 100 * full_intervals["Covered"].mean()

    negative_forecasts = int(
        (full_prediction < 0).sum()
    )

    negative_lower_bounds = int(
        (full_intervals["Lower_95"] < 0).sum()
    )

    efficient_test_records.append({
        "Model": name,
        "Operational": operational,
        "Estimation_Observations": int(
            efficient_estimation_results.loc[
                name, "Estimation_Observations"
            ]
        ),
        "Forecast_Origins": number_origins,
        "Forecast_Observations": len(full_prediction),
        **metrics,
        "Coverage (%)": coverage,
        "Mean_Interval_Width": full_intervals["Interval_Width"].mean(),
        "Mean_Interval_Score": full_intervals["Interval_Score"].mean(),
        "Negative_Forecasts": negative_forecasts,
        "Negative_Lower_Bounds": negative_lower_bounds
    })

    efficient_test_predictions[name] = full_prediction
    efficient_test_intervals[name] = full_intervals
    efficient_test_end_states[name] = state

    long_forecasts = full_intervals.copy()

    long_forecasts["Model"] = name
    long_forecasts["Operational"] = operational

    efficient_forecast_records.append(long_forecasts)

    full_intervals.to_csv(
        OUTPUT_DIR / f"{name}_efficient_test_forecasts.csv"
    )

    state.save(
        str(MODEL_DIR / f"{name}_efficient_test_end_state.pkl")
    )

    print("Operational:", operational)
    print("Forecast observations:", len(full_prediction))
    print("Forecast origins:", number_origins)

    print(f"MAE: {metrics['MAE']:.4f}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"MAPE: {metrics['MAPE (%)']:.4f}%")
    print(f"sMAPE: {metrics['sMAPE (%)']:.4f}%")

    print(f"95% interval coverage: {coverage:.2f}%")

    print(
        "Mean interval width:",
        round(full_intervals["Interval_Width"].mean(), 4)
    )

    print("Negative forecasts:", negative_forecasts)
    print("Negative lower bounds:", negative_lower_bounds)
    print("Parameters unchanged: Yes")

    print(
        f"Model execution time: "
        f"{time.time() - model_start:.2f} seconds"
    )

# 5. Consolidate evaluation tables

efficient_test_results = pd.DataFrame(
    efficient_test_records
).set_index("Model")

efficient_daily_test_results = pd.DataFrame(
    efficient_daily_records
)

efficient_all_test_forecasts = pd.concat(
    efficient_forecast_records
)

efficient_operational_test_results = (
    efficient_test_results.loc[operational_names]
    .sort_values("RMSE")
)

efficient_conditional_test_results = (
    efficient_test_results.loc[[conditional_name]]
)

print("\n" + "=" * 70)
print("OPERATIONAL TEST PERFORMANCE")
print("=" * 70)

display(efficient_operational_test_results.round(4))

print("\nCONDITIONAL TEST PERFORMANCE")
print("Not eligible for operational model ranking.")

display(efficient_conditional_test_results.round(4))

# 6. Compare explanatory-variable contributions

reference_rmse = efficient_test_results.loc[
    "SARIMA_Matched", "RMSE"
]

calendar_rmse = efficient_test_results.loc[
    "SARIMAX_Calendar_Matched", "RMSE"
]

historical_rmse = efficient_test_results.loc[
    "SARIMAX_Historical_Measured", "RMSE"
]

conditional_rmse = efficient_test_results.loc[
    conditional_name, "RMSE"
]

weekly_rmse = evaluate_forecast(
    test,
    forecast_results["Weekly_Naive"]
)["RMSE"]

efficient_test_improvement = pd.DataFrame([
    {
        "Comparison": "Calendar vs Matched SARIMA",
        "Reference_RMSE": reference_rmse,
        "Model_RMSE": calendar_rmse
    },
    {
        "Comparison": "Historical vs Matched SARIMA",
        "Reference_RMSE": reference_rmse,
        "Model_RMSE": historical_rmse
    },
    {
        "Comparison": "Historical vs Calendar",
        "Reference_RMSE": calendar_rmse,
        "Model_RMSE": historical_rmse
    },
    {
        "Comparison": "Conditional vs Calendar (Conditional only)",
        "Reference_RMSE": calendar_rmse,
        "Model_RMSE": conditional_rmse
    }
])

for name in operational_names:

    efficient_test_improvement.loc[
        len(efficient_test_improvement)
    ] = {
        "Comparison": f"{name} vs Weekly Naive",
        "Reference_RMSE": weekly_rmse,
        "Model_RMSE": efficient_test_results.loc[name, "RMSE"]
    }

efficient_test_improvement["RMSE_Reduction (%)"] = (
    100 * (
        efficient_test_improvement["Reference_RMSE"]
        - efficient_test_improvement["Model_RMSE"]
    )
    / efficient_test_improvement["Reference_RMSE"]
)

print("\nRMSE IMPROVEMENT COMPARISON")
print("Positive values indicate improved accuracy.")

display(efficient_test_improvement.round(4))

# 7. Evaluate prediction intervals by forecast horizon

efficient_horizon_summary = (
    efficient_all_test_forecasts
    .groupby(["Model", "Horizon"])
    .agg(
        Coverage=("Covered", "mean"),
        Mean_Interval_Width=("Interval_Width", "mean"),
        Mean_Interval_Score=("Interval_Score", "mean")
    )
    .reset_index()
)

efficient_horizon_summary["Coverage (%)"] = (
    100 * efficient_horizon_summary.pop("Coverage")
)

# 8. Update the overall operational model comparison

efficient_model_names = {
    "SARIMA_Matched": "SARIMA_Matched_90Day",
    "SARIMAX_Calendar_Matched": "SARIMAX_Calendar_90Day",
    "SARIMAX_Historical_Measured": "SARIMAX_Historical_90Day"
}

metric_columns = [
    "MAE", "RMSE", "MAPE (%)", "sMAPE (%)"
]

for name, comparison_name in efficient_model_names.items():

    forecast_results[comparison_name] = (
        efficient_test_predictions[name]
    )

    model_results.loc[
        comparison_name, metric_columns
    ] = efficient_test_results.loc[
        name, metric_columns
    ].to_numpy()

assert conditional_name not in model_results.index
assert conditional_name not in forecast_results.columns

print("\nUPDATED OVERALL OPERATIONAL MODEL RANKING")

display(model_results.sort_values("RMSE").round(4))

# 9. Visualise test forecasts and prediction intervals

fig, axes = plt.subplots(
    4, 1,
    figsize=(18, 14),
    sharex=True
)

for ax, name in zip(axes, model_labels):

    results = efficient_test_intervals[name]

    ax.plot(
        test.index,
        test,
        color="black",
        linewidth=1,
        label="Actual"
    )

    ax.plot(
        results.index,
        results["Forecast"],
        color="steelblue",
        linewidth=1.2,
        label="24-hour forecast"
    )

    ax.fill_between(
        results.index,
        results["Lower_95"],
        results["Upper_95"],
        color="steelblue",
        alpha=0.15,
        label="95% prediction interval"
    )

    label = model_labels[name]

    if name == conditional_name:
        label += " (Conditional only)"

    rmse = efficient_test_results.loc[name, "RMSE"]

    coverage = efficient_test_results.loc[
        name, "Coverage (%)"
    ]

    ax.set_title(
        f"{label} | RMSE: {rmse:.4f} kW "
        f"| Coverage: {coverage:.2f}%"
    )

    ax.set_ylabel("Demand (kW)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2)

axes[-1].set_xlabel("Date")

fig.suptitle(
    "Rolling 24-Hour SARIMA and SARIMAX Test Forecasts\n"
    "Common 90-Day Parameter Estimation Window",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

plt.savefig(
    FIGURE_DIR / "efficient_sarimax_test_forecasts.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 10. Compare operational forecasting accuracy

rmse_comparison = pd.concat([
    pd.Series({"Weekly Seasonal Naive": weekly_rmse}),
    efficient_operational_test_results["RMSE"]
    .rename(index=model_labels)
]).sort_values()

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    rmse_comparison.index,
    rmse_comparison.values,
    color="steelblue"
)

ax.invert_yaxis()

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=5
)

ax.set_xlim(0, rmse_comparison.max() * 1.2)
ax.set_xlabel("Test RMSE (kW)")

ax.set_title(
    "Matched Operational Forecast Accuracy\n"
    "Lower RMSE Indicates Better Performance"
)

ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "efficient_sarimax_rmse_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 11. Save forecasts, evaluation results and comparison tables

efficient_test_results.to_csv(
    OUTPUT_DIR / "efficient_sarimax_test_results.csv"
)

efficient_operational_test_results.to_csv(
    OUTPUT_DIR / "efficient_sarimax_operational_results.csv"
)

efficient_conditional_test_results.to_csv(
    OUTPUT_DIR / "efficient_sarimax_conditional_results.csv"
)

efficient_daily_test_results.to_csv(
    OUTPUT_DIR / "efficient_sarimax_daily_test_results.csv",
    index=False
)

efficient_all_test_forecasts.to_csv(
    OUTPUT_DIR / "efficient_sarimax_all_test_forecasts.csv"
)

efficient_test_improvement.to_csv(
    OUTPUT_DIR / "efficient_sarimax_test_improvement.csv",
    index=False
)

efficient_horizon_summary.to_csv(
    OUTPUT_DIR / "efficient_sarimax_horizon_summary.csv",
    index=False
)

pd.to_pickle(
    efficient_test_predictions,
    OUTPUT_DIR / "efficient_sarimax_test_predictions.pkl"
)

pd.to_pickle(
    efficient_test_intervals,
    OUTPUT_DIR / "efficient_sarimax_test_intervals.pkl"
)

forecast_results.to_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results.to_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

forecast_results.to_csv(
    OUTPUT_DIR / "all_model_forecasts.csv"
)

model_results.sort_values("RMSE").to_csv(
    OUTPUT_DIR / "model_comparison.csv"
)

# 12. Final verification

best_matched_operational = (
    efficient_operational_test_results.index[0]
)

assert len(efficient_test_results) == 4

assert len(efficient_daily_test_results) == (
    len(model_labels) * number_origins
)

assert len(efficient_all_test_forecasts) == (
    len(model_labels) * len(test)
)

assert efficient_all_test_forecasts["Forecast"].notna().all()

print("\n" + "=" * 70)
print("FINAL TEST FORECAST VERIFICATION")
print("=" * 70)

print("Models evaluated:", len(efficient_test_results))
print("Operational models:", len(operational_names))
print("Conditional models: 1")
print("Forecast origins per model:", number_origins)

print(
    "Total forecast origins:",
    len(efficient_daily_test_results)
)

print(
    "Total forecast observations:",
    len(efficient_all_test_forecasts)
)

print(
    "Missing forecasts:",
    efficient_all_test_forecasts["Forecast"].isna().sum()
)

print(
    "Negative forecasts:",
    efficient_test_results["Negative_Forecasts"].sum()
)

print("Forecast timestamps aligned: Yes")
print("Parameters changed: No")
print("New models fitted: 0")
print("Test observations used for parameter estimation: 0")
print("Conditional model excluded from operational ranking: Yes")

print(
    "Best matched operational model:",
    best_matched_operational
)

print(
    "Best matched operational RMSE:",
    round(
        efficient_operational_test_results.iloc[0]["RMSE"],
        4
    )
)

print(
    f"Total execution time: "
    f"{time.time() - step57_start:.2f} seconds"
)

print("\nSTEP 57.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 188 (zero-based) =====
# Step 58.2 - Final SARIMAX future forecasting

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import (
    SARIMAX,
    SARIMAXResults
)

step58_start = time.time()

FORECAST_HORIZON = 24

print("=" * 70)
print("FINAL SARIMAX SUMMARY AND NEXT-24-HOUR FORECAST")
print("=" * 70)

# 1. Load datasets and saved results

hourly = pd.read_pickle(
    DATA_DIR / "hourly_dataset.pkl"
)

measured_train_clean = pd.read_pickle(
    DATA_DIR / "measured_train_clean.pkl"
)

measured_test = pd.read_pickle(
    DATA_DIR / "measured_test.pkl"
)

matched_scalers = pd.read_pickle(
    MODEL_DIR / "measured_sarimax_validation_scalers.pkl"
)

sarimax_feature_datasets = pd.read_pickle(
    DATA_DIR / "sarimax_feature_datasets.pkl"
)

efficient_test_results = pd.read_csv(
    OUTPUT_DIR / "efficient_sarimax_test_results.csv",
    index_col="Model"
)

matched_validation_results = pd.read_csv(
    OUTPUT_DIR / "measured_sarimax_validation_results.csv",
    index_col="Model"
)

model_results = pd.read_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

target_column = "Global_active_power"

measured_variables = [
    "Global_reactive_power",
    "Voltage",
    "Global_intensity"
]

required_columns = [target_column] + measured_variables

# 2. Construct complete available history

additional_observations = hourly.loc[
    hourly.index > measured_test.index.max(),
    required_columns
].copy()

full_measured_history = pd.concat([
    measured_train_clean[required_columns],
    measured_test[required_columns],
    additional_observations
]).sort_index().asfreq("h")

assert full_measured_history.index.is_unique
assert full_measured_history.notna().all().all()
assert len(full_measured_history) == 34587

latest_timestamp = full_measured_history.index.max()

future_index = pd.date_range(
    start=latest_timestamp + pd.Timedelta(hours=1),
    periods=FORECAST_HORIZON,
    freq="h"
)

assert len(additional_observations) == 21

print("Available historical observations:",
      len(full_measured_history))

print("Additional observations after test:",
      len(additional_observations))

print("Latest available observation:", latest_timestamp)
print("Future forecast start:", future_index.min())
print("Future forecast end:", future_index.max())

# 3. Construct calendar explanatory variables

def create_sarimax_exog(index):
    """Create calendar and weekly seasonal features."""

    features = pd.DataFrame(index=index)

    hour_of_week = index.dayofweek * 24 + index.hour

    features["Weekend"] = (
        index.dayofweek >= 5
    ).astype(float)

    for k in range(1, 4):

        angle = 2 * np.pi * k * hour_of_week / 168

        features[f"Weekly_Sin_{k}"] = np.sin(angle)
        features[f"Weekly_Cos_{k}"] = np.cos(angle)

    return features.astype(float)


# 4. Construct leakage-free future measured features

extended_index = full_measured_history.index.append(
    future_index
)

extended_history = full_measured_history.reindex(
    extended_index
)

assert extended_history.loc[
    future_index, required_columns
].isna().all().all()

calendar_features = create_sarimax_exog(
    extended_index
)

lagged_features = pd.DataFrame(index=extended_index)
rolling_features = pd.DataFrame(index=extended_index)

for column in measured_variables:

    for lag in [24, 168]:

        lagged_features[f"{column}_Lag_{lag}"] = (
            extended_history[column].shift(lag)
        )

    rolling_features[f"{column}_Rolling_Mean_24"] = (
        extended_history[column]
        .shift(24)
        .rolling(24, min_periods=24)
        .mean()
    )

operational_features = pd.concat([
    calendar_features,
    lagged_features,
    rolling_features
], axis=1)

# Preserve the original feature order

calendar_columns = list(
    sarimax_feature_datasets["calendar_train"].columns
)

operational_columns = list(
    sarimax_feature_datasets["operational_train"].columns
)

calendar_features = calendar_features[calendar_columns]
operational_features = operational_features[operational_columns]

# Verify reconstructed historical features

reference_test_calendar = (
    sarimax_feature_datasets["calendar_test"]
)

reference_test_operational = (
    sarimax_feature_datasets["operational_test"]
)

np.testing.assert_allclose(
    calendar_features.loc[
        reference_test_calendar.index
    ].to_numpy(),
    reference_test_calendar.to_numpy(),
    rtol=1e-8,
    atol=1e-10
)

np.testing.assert_allclose(
    operational_features.loc[
        reference_test_operational.index
    ].to_numpy(),
    reference_test_operational.to_numpy(),
    rtol=1e-8,
    atol=1e-10
)

assert calendar_features.loc[
    future_index
].notna().all().all()

assert operational_features.loc[
    future_index
].notna().all().all()

# Check that all measured features are available at the origin

latest_lag24_source = (
    future_index.max() - pd.Timedelta(hours=24)
)

latest_lag168_source = (
    future_index.max() - pd.Timedelta(hours=168)
)

latest_rolling_source = (
    future_index.max() - pd.Timedelta(hours=24)
)

assert latest_lag24_source <= latest_timestamp
assert latest_lag168_source <= latest_timestamp
assert latest_rolling_source <= latest_timestamp

print("\nFEATURE AVAILABILITY VERIFICATION")

print("Calendar features:", len(calendar_columns))

print("Total operational features:",
      len(operational_columns))

print("Latest lag-24 source:", latest_lag24_source)
print("Latest lag-168 source:", latest_lag168_source)
print("Latest rolling source:", latest_rolling_source)

print("Historical feature reconstruction: Passed")
print("Future feature availability: Passed")
print("Realised future measurements used: No")

# 5. Define operational models

future_specifications = {
    "SARIMA_Matched": None,
    "SARIMAX_Calendar_Matched": calendar_features,
    "SARIMAX_Historical_Measured": operational_features
}

future_model_labels = {
    "SARIMA_Matched": "SARIMA (90-day)",
    "SARIMAX_Calendar_Matched": "Calendar SARIMAX (90-day)",
    "SARIMAX_Historical_Measured":
        "Historical SARIMAX (90-day)",
    "SARIMA": "SARIMA (full training)"
}

future_matched_forecasts = {}
future_summary_records = []

# 6. Generate matched operational future forecasts

for name, features in future_specifications.items():

    print("\n" + "=" * 70)
    print("MODEL:", future_model_labels[name])
    print("=" * 70)

    state = SARIMAXResults.load(
        str(
            MODEL_DIR /
            f"{name}_efficient_test_end_state.pkl"
        )
    )

    assert (
        state.model.data.row_labels.max()
        + pd.Timedelta(hours=1)
        == additional_observations.index.min()
    )

    original_parameters = np.asarray(
        state.params
    ).copy()

    if features is None:

        updated_state = state.extend(
            additional_observations[target_column]
        )

        prediction = updated_state.get_forecast(
            steps=FORECAST_HORIZON
        )

    else:

        scaler = matched_scalers[name]

        X_additional_raw = features.loc[
            additional_observations.index
        ]

        X_future_raw = features.loc[future_index]

        X_additional = pd.DataFrame(
            scaler.transform(X_additional_raw),
            index=X_additional_raw.index,
            columns=X_additional_raw.columns
        )

        X_future = pd.DataFrame(
            scaler.transform(X_future_raw),
            index=X_future_raw.index,
            columns=X_future_raw.columns
        )

        assert np.isfinite(
            X_additional.to_numpy()
        ).all()

        assert np.isfinite(
            X_future.to_numpy()
        ).all()

        assert list(X_future.columns) == list(
            state.model.exog_names
        )

        updated_state = state.extend(
            additional_observations[target_column],
            exog=X_additional
        )

        prediction = updated_state.get_forecast(
            steps=FORECAST_HORIZON,
            exog=X_future
        )

    # Confirm that state updates did not change parameters

    np.testing.assert_allclose(
        np.asarray(updated_state.params),
        original_parameters,
        rtol=0,
        atol=0
    )

    assert (
        updated_state.model.data.row_labels.max()
        == latest_timestamp
    )

    predicted_mean = prediction.predicted_mean
    intervals = prediction.conf_int(alpha=0.05)

    assert predicted_mean.index.equals(future_index)
    assert intervals.index.equals(future_index)

    future_forecast = pd.DataFrame({
        "Forecast_kW": predicted_mean,
        "Lower_95_kW": intervals.iloc[:, 0],
        "Upper_95_kW": intervals.iloc[:, 1]
    })

    assert np.isfinite(
        future_forecast.to_numpy()
    ).all()

    assert (
        future_forecast["Lower_95_kW"]
        <= future_forecast["Forecast_kW"]
    ).all()

    assert (
        future_forecast["Upper_95_kW"]
        >= future_forecast["Forecast_kW"]
    ).all()

    future_matched_forecasts[name] = future_forecast

    future_forecast.to_csv(
        OUTPUT_DIR / f"{name}_next_24_hours.csv"
    )

    updated_state.save(
        str(
            MODEL_DIR /
            f"{name}_efficient_latest_state.pkl"
        )
    )

    print("Forecast observations:", len(future_forecast))

    print("Mean forecast (kW):",
          round(predicted_mean.mean(), 4))

    print("Minimum forecast (kW):",
          round(predicted_mean.min(), 4))

    print("Maximum forecast (kW):",
          round(predicted_mean.max(), 4))

    print("Parameters unchanged: Yes")
    print("Forecast saved successfully.")

# 7. Generate original full-training SARIMA forecast

full_training_fit = SARIMAXResults.load(
    str(MODEL_DIR / "final_sarima_fit.pkl")
)

full_training_model = SARIMAX(
    full_measured_history[target_column],
    order=full_training_fit.model.order,
    seasonal_order=full_training_fit.model.seasonal_order,
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

# Filter the complete history without re-estimating parameters

full_training_state = full_training_model.filter(
    full_training_fit.params,
    low_memory=False
)

full_training_prediction = (
    full_training_state.get_forecast(
        steps=FORECAST_HORIZON
    )
)

full_training_intervals = (
    full_training_prediction.conf_int(alpha=0.05)
)

assert full_training_prediction.predicted_mean.index.equals(
    future_index
)

assert full_training_intervals.index.equals(future_index)

future_matched_forecasts["SARIMA"] = pd.DataFrame({
    "Forecast_kW":
        full_training_prediction.predicted_mean,
    "Lower_95_kW":
        full_training_intervals.iloc[:, 0],
    "Upper_95_kW":
        full_training_intervals.iloc[:, 1]
})

future_matched_forecasts["SARIMA"].to_csv(
    OUTPUT_DIR / "full_training_sarima_next_24_hours.csv"
)

# 8. Summarise future forecasts

for name, forecast in future_matched_forecasts.items():

    assert forecast.index.equals(future_index)
    assert np.isfinite(forecast.to_numpy()).all()

    assert (
        forecast["Lower_95_kW"] <= forecast["Forecast_kW"]
    ).all()

    assert (
        forecast["Upper_95_kW"] >= forecast["Forecast_kW"]
    ).all()

    forecast["Interval_Width_kW"] = (
        forecast["Upper_95_kW"]
        - forecast["Lower_95_kW"]
    )

    if name == "SARIMA":

        test_rmse = model_results.loc["SARIMA", "RMSE"]
        estimation_observations = full_training_fit.nobs

    else:

        test_rmse = efficient_test_results.loc[name, "RMSE"]
        estimation_observations = 2160

    future_summary_records.append({
        "Model": name,
        "Estimation_Observations": estimation_observations,
        "Test_RMSE": test_rmse,
        "Mean_Forecast_kW": forecast["Forecast_kW"].mean(),
        "Minimum_Forecast_kW": forecast["Forecast_kW"].min(),
        "Maximum_Forecast_kW": forecast["Forecast_kW"].max(),
        "Total_Forecast_Energy_kWh":
            forecast["Forecast_kW"].sum(),
        "Peak_Forecast_Time":
            forecast["Forecast_kW"].idxmax(),
        "Mean_Interval_Width_kW":
            forecast["Interval_Width_kW"].mean(),
        "Negative_Forecasts":
            int((forecast["Forecast_kW"] < 0).sum()),
        "Negative_Lower_Bounds":
            int((forecast["Lower_95_kW"] < 0).sum())
    })

future_sarimax_summary = pd.DataFrame(
    future_summary_records
).set_index("Model").sort_values("Test_RMSE")

print("\n" + "=" * 70)
print("NEXT-24-HOUR FORECAST SUMMARY")
print("=" * 70)

display(future_sarimax_summary.round(4))

# 9. Consolidate hourly forecasts

future_sarimax_comparison = pd.DataFrame(
    index=future_index
)

for name, forecast in future_matched_forecasts.items():

    future_sarimax_comparison[name] = (
        forecast["Forecast_kW"]
    )

assert future_sarimax_comparison.shape == (24, 4)
assert future_sarimax_comparison.notna().all().all()

print("\nHOURLY FUTURE FORECASTS (kW)")

display(future_sarimax_comparison.round(4))

# 10. Plot operational future forecasts

fig, ax = plt.subplots(figsize=(16, 6))

recent_history = full_measured_history[
    target_column
].iloc[-72:]

ax.plot(
    recent_history.index,
    recent_history,
    color="black",
    linewidth=1.5,
    label="Observed demand"
)

for name, forecast in future_matched_forecasts.items():

    ax.plot(
        forecast.index,
        forecast["Forecast_kW"],
        linewidth=1.8,
        label=future_model_labels[name]
    )

reference_forecast = future_matched_forecasts["SARIMA"]

ax.fill_between(
    reference_forecast.index,
    reference_forecast["Lower_95_kW"],
    reference_forecast["Upper_95_kW"],
    color="steelblue",
    alpha=0.15,
    label="Full-training SARIMA 95% interval"
)

ax.axvline(
    latest_timestamp,
    color="darkred",
    linestyle="--",
    linewidth=1.3,
    label="Forecast origin"
)

ax.set_title(
    "Next-24-Hour Operational Electricity Demand Forecasts",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Datetime")
ax.set_ylabel("Electricity demand (kW)")
ax.legend(fontsize=9)
ax.grid(alpha=0.2)

fig.autofmt_xdate()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "final_sarimax_next_24_hours.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 11. Consolidate Part 5 results

part5_final_summary = efficient_test_results[
    [
        "Operational",
        "Estimation_Observations",
        "MAE",
        "RMSE",
        "MAPE (%)",
        "sMAPE (%)",
        "Coverage (%)",
        "Mean_Interval_Width"
    ]
].copy()

part5_final_summary["Validation_RMSE"] = (
    matched_validation_results["RMSE"]
)

part5_final_summary["RMSE_Reduction_vs_Weekly_Naive (%)"] = (
    100 * (
        model_results.loc["Weekly_Naive", "RMSE"]
        - part5_final_summary["RMSE"]
    )
    / model_results.loc["Weekly_Naive", "RMSE"]
)

# Exclude conditional models from operational benchmark gains

part5_final_summary.loc[
    ~part5_final_summary["Operational"],
    "RMSE_Reduction_vs_Weekly_Naive (%)"
] = np.nan

print("\n" + "=" * 70)
print("FINAL PART 5 - SARIMAX PERFORMANCE SUMMARY")
print("=" * 70)

display(part5_final_summary.round(4))

# 12. Save final outputs

future_sarimax_summary.to_csv(
    OUTPUT_DIR / "final_sarimax_future_summary.csv"
)

future_sarimax_comparison.to_csv(
    OUTPUT_DIR / "final_sarimax_future_comparison.csv"
)

pd.to_pickle(
    future_matched_forecasts,
    OUTPUT_DIR / "final_sarimax_future_forecasts.pkl"
)

part5_final_summary.to_csv(
    OUTPUT_DIR / "part5_final_sarimax_summary.csv"
)

# 13. Final verification

print("\n" + "=" * 70)
print("FINAL PART 5 VERIFICATION")
print("=" * 70)

print("Operational future models:",
      len(future_matched_forecasts))

print("Forecast observations per model:",
      FORECAST_HORIZON)

print("Total future forecast observations:",
      sum(
          len(forecast)
          for forecast in future_matched_forecasts.values()
      ))

print("Missing future forecasts:",
      future_sarimax_comparison.isna().sum().sum())

print("Negative future forecasts:",
      int((future_sarimax_comparison < 0).sum().sum()))

print("Forecast timestamps aligned: Yes")
print("Future measured observations used: 0")
print("New parameter estimations: 0")
print("Conditional future forecasts generated: 0")

print("Best matched operational model:",
      efficient_test_results.loc[
          efficient_test_results["Operational"]
      ]["RMSE"].idxmin())

print("Best overall operational model in saved results:",
      model_results["RMSE"].idxmin())

print(
    f"Total execution time: "
    f"{time.time() - step58_start:.2f} seconds"
)

print("\nSTEP 58.2 COMPLETED SUCCESSFULLY.")
print("PART 5 - SARIMAX ANALYSIS COMPLETED.")
print("=" * 70)

# ===== Notebook cell 191 (zero-based) =====
# Step 59.2 - Leakage-free XGBoost feature engineering

import time
import numpy as np
import pandas as pd

step59_start = time.time()

FORECAST_HORIZON = 24
VALIDATION_HOURS = 336

target_column = "Global_active_power"

measured_variables = [
    "Global_reactive_power",
    "Voltage",
    "Global_intensity"
]

required_columns = [target_column] + measured_variables

print("=" * 70)
print("LEAKAGE-FREE XGBOOST FEATURE ENGINEERING")
print("=" * 70)

# 1. Load the prepared datasets

measured_train_clean = pd.read_pickle(
    DATA_DIR / "measured_train_clean.pkl"
)

measured_test = pd.read_pickle(
    DATA_DIR / "measured_test.pkl"
)

train_clean = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

measured_history = pd.concat([
    measured_train_clean[required_columns],
    measured_test[required_columns]
]).sort_index().asfreq("h")

test = measured_test[target_column].copy()

assert len(train_clean) == 34230
assert len(test) == 336
assert measured_history.index.is_unique
assert measured_history.notna().all().all()

assert measured_train_clean.index.equals(train_clean.index)
assert train_clean.index.max() < test.index.min()

np.testing.assert_allclose(
    measured_train_clean[target_column].to_numpy(),
    train_clean.to_numpy()
)

print("Original training observations:", len(train_clean))
print("Test observations:", len(test))
print("Combined historical observations:", len(measured_history))


# 2. Create forecasting features

def create_xgboost_features(history):
    """Create calendar, historical and conditional forecasting features."""

    index = history.index
    demand = history[target_column]

    features = pd.DataFrame(index=index)

    # Group A: Calendar features

    features["Hour"] = index.hour
    features["Day_of_Week"] = index.dayofweek
    features["Month"] = index.month
    features["Day_of_Year"] = index.dayofyear
    features["Weekend"] = (index.dayofweek >= 5).astype(int)

    features["Hour_Sin"] = np.sin(
        2 * np.pi * index.hour / 24
    )

    features["Hour_Cos"] = np.cos(
        2 * np.pi * index.hour / 24
    )

    hour_of_week = index.dayofweek * 24 + index.hour

    features["Weekly_Sin"] = np.sin(
        2 * np.pi * hour_of_week / 168
    )

    features["Weekly_Cos"] = np.cos(
        2 * np.pi * hour_of_week / 168
    )

    features["Annual_Sin"] = np.sin(
        2 * np.pi * (index.dayofyear - 1) / 365.25
    )

    features["Annual_Cos"] = np.cos(
        2 * np.pi * (index.dayofyear - 1) / 365.25
    )

    calendar_columns = list(features.columns)

    # Group B: Historical demand lags

    demand_lag_columns = []

    for lag in [24, 48, 72, 96, 120, 144, 168]:

        column = f"Demand_Lag_{lag}"
        features[column] = demand.shift(lag)
        demand_lag_columns.append(column)

    # Group C: Historical demand rolling statistics
    # Shift by 24 hours to avoid using future demand.

    demand_rolling_columns = []
    shifted_demand = demand.shift(24)

    for window in [24, 48, 168]:

        rolling = shifted_demand.rolling(
            window=window,
            min_periods=window
        )

        statistics = {
            "Mean": rolling.mean(),
            "Std": rolling.std(),
            "Min": rolling.min(),
            "Max": rolling.max()
        }

        for statistic, values in statistics.items():

            column = f"Demand_Rolling_{statistic}_{window}"

            features[column] = values
            demand_rolling_columns.append(column)

    # Group D: Historical electrical measurements

    measured_feature_columns = []

    for variable in measured_variables:

        for lag in [24, 168]:

            column = f"{variable}_Lag_{lag}"

            features[column] = history[variable].shift(lag)
            measured_feature_columns.append(column)

        for window in [24, 168]:

            rolling = (
                history[variable]
                .shift(24)
                .rolling(
                    window=window,
                    min_periods=window
                )
            )

            statistics = {
                "Mean": rolling.mean(),
                "Std": rolling.std()
            }

            for statistic, values in statistics.items():

                column = (
                    f"{variable}_Rolling_"
                    f"{statistic}_{window}"
                )

                features[column] = values
                measured_feature_columns.append(column)

    # Group E: Contemporaneous measurements
    # These are used only in the conditional experiment.

    conditional_columns = []

    for variable in measured_variables:

        column = f"{variable}_Contemporaneous"

        features[column] = history[variable]
        conditional_columns.append(column)

    feature_groups = {
        "Calendar": calendar_columns,
        "Demand_Lags": demand_lag_columns,
        "Demand_Rolling": demand_rolling_columns,
        "Historical_Measured": measured_feature_columns,
        "Conditional_Measured": conditional_columns
    }

    return features.astype(float), feature_groups


# 3. Generate the complete feature matrix

xgb_features, xgb_feature_groups = (
    create_xgboost_features(measured_history)
)

xgb_operational_columns = (
    xgb_feature_groups["Calendar"]
    + xgb_feature_groups["Demand_Lags"]
    + xgb_feature_groups["Demand_Rolling"]
    + xgb_feature_groups["Historical_Measured"]
)

xgb_conditional_columns = (
    xgb_feature_groups["Conditional_Measured"]
)

assert len(xgb_operational_columns) == 48
assert len(xgb_conditional_columns) == 3
assert xgb_features.columns.is_unique

assert not set(xgb_operational_columns).intersection(
    xgb_conditional_columns
)


# 4. Define feature ablation specifications

xgb_specifications = {

    "XGBoost_Calendar":
        xgb_feature_groups["Calendar"],

    "XGBoost_Lags":
        xgb_feature_groups["Calendar"]
        + xgb_feature_groups["Demand_Lags"],

    "XGBoost_Rolling":
        xgb_feature_groups["Calendar"]
        + xgb_feature_groups["Demand_Lags"]
        + xgb_feature_groups["Demand_Rolling"],

    "XGBoost_Historical_Measured":
        xgb_operational_columns,

    "XGBoost_Conditional_Measured":
        xgb_operational_columns
        + xgb_conditional_columns
}


# 5. Construct a common matched dataset

xgb_dataset = xgb_features.copy()
xgb_dataset[target_column] = measured_history[target_column]

original_observations = len(xgb_dataset)

# Remove initial rows without sufficient historical information.
xgb_dataset = xgb_dataset.dropna()

removed_observations = (
    original_observations - len(xgb_dataset)
)

assert removed_observations == 191
assert np.isfinite(xgb_dataset.to_numpy()).all()


# 6. Split the data chronologically

xgb_train = xgb_dataset.loc[
    xgb_dataset.index < test.index.min()
].copy()

xgb_test = xgb_dataset.loc[test.index].copy()

xgb_development = xgb_train.iloc[
    :-VALIDATION_HOURS
].copy()

xgb_validation = xgb_train.iloc[
    -VALIDATION_HOURS:
].copy()

assert len(xgb_train) == 34039
assert len(xgb_development) == 33703
assert len(xgb_validation) == 336
assert len(xgb_test) == 336

assert (
    xgb_development.index.max()
    < xgb_validation.index.min()
)

assert (
    xgb_validation.index.max()
    < xgb_test.index.min()
)

assert xgb_test.index.equals(test.index)

np.testing.assert_allclose(
    xgb_test[target_column].to_numpy(),
    test.to_numpy()
)


# 7. Verify feature availability at every forecast origin

xgb_availability_records = []

for partition_name, partition in {
    "Validation": xgb_validation,
    "Test": xgb_test
}.items():

    for start in range(
        0, len(partition), FORECAST_HORIZON
    ):

        forecast_index = partition.index[
            start:start + FORECAST_HORIZON
        ]

        forecast_origin = (
            forecast_index.min()
            - pd.Timedelta(hours=1)
        )

        # Retain only observations known at the forecast origin.

        available_history = measured_history.loc[
            :forecast_origin
        ].copy()

        extended_index = available_history.index.append(
            forecast_index
        )

        origin_history = available_history.reindex(
            extended_index
        )

        # All future measurements must remain unknown.

        assert origin_history.loc[
            forecast_index, required_columns
        ].isna().all().all()

        reconstructed_features, _ = (
            create_xgboost_features(origin_history)
        )

        reconstructed_operational = (
            reconstructed_features.loc[
                forecast_index,
                xgb_operational_columns
            ]
        )

        reference_operational = xgb_dataset.loc[
            forecast_index,
            xgb_operational_columns
        ]

        assert reconstructed_operational.notna().all().all()

        # Confirm that operational features can be reconstructed
        # without accessing future observations.

        np.testing.assert_allclose(
            reconstructed_operational.to_numpy(),
            reference_operational.to_numpy(),
            rtol=1e-8,
            atol=1e-10
        )

        latest_lag_source = (
            forecast_index.max()
            - pd.Timedelta(hours=24)
        )

        latest_rolling_source = (
            forecast_index.max()
            - pd.Timedelta(hours=24)
        )

        assert latest_lag_source <= forecast_origin
        assert latest_rolling_source <= forecast_origin

        assert reconstructed_features.loc[
            forecast_index,
            xgb_conditional_columns
        ].isna().all().all()

        xgb_availability_records.append({
            "Partition": partition_name,
            "Forecast_Origin": forecast_origin,
            "Forecast_Start": forecast_index.min(),
            "Forecast_End": forecast_index.max(),
            "Latest_Lag_Source": latest_lag_source,
            "Latest_Rolling_Source": latest_rolling_source,
            "Operational_Features_Available": True,
            "Conditional_Features_Available": False,
            "Leakage_Free": True
        })

xgb_availability_checks = pd.DataFrame(
    xgb_availability_records
)

assert len(xgb_availability_checks) == 28
assert xgb_availability_checks["Leakage_Free"].all()


# 8. Summarise feature groups

xgb_feature_summary_records = []

for group, columns in xgb_feature_groups.items():

    xgb_feature_summary_records.append({
        "Feature_Group": group,
        "Number_of_Features": len(columns),
        "Available_At_Forecast_Origin":
            group != "Conditional_Measured"
    })

xgb_feature_summary = pd.DataFrame(
    xgb_feature_summary_records
)

print("\nFEATURE GROUP SUMMARY")
display(xgb_feature_summary)


# 9. Summarise model specifications

xgb_specification_summary = pd.DataFrame([
    {
        "Model": name,
        "Features": len(columns),
        "Operational":
            name != "XGBoost_Conditional_Measured",
        "Development_Rows": len(xgb_development),
        "Validation_Rows": len(xgb_validation),
        "Training_Rows": len(xgb_train),
        "Test_Rows": len(xgb_test)
    }
    for name, columns in xgb_specifications.items()
]).set_index("Model")

print("\nXGBOOST MODEL SPECIFICATIONS")
display(xgb_specification_summary)


# 10. Summarise chronological partitions

xgb_partition_summary = pd.DataFrame([
    {
        "Partition": name,
        "Observations": len(dataset),
        "Start": dataset.index.min(),
        "End": dataset.index.max(),
        "Missing_Values": dataset.isna().sum().sum()
    }
    for name, dataset in {
        "Development": xgb_development,
        "Validation": xgb_validation,
        "Full_Training": xgb_train,
        "Test": xgb_test
    }.items()
]).set_index("Partition")

print("\nCHRONOLOGICAL DATASET PARTITIONS")
display(xgb_partition_summary)


# 11. Inspect feature availability checks

print("\nFEATURE AVAILABILITY CHECKS")

display(xgb_availability_checks.head(3))
display(xgb_availability_checks.tail(3))


# 12. Save datasets and feature metadata

xgb_feature_datasets = {
    "development": xgb_development,
    "validation": xgb_validation,
    "train": xgb_train,
    "test": xgb_test,
    "feature_groups": xgb_feature_groups,
    "specifications": xgb_specifications,
    "operational_columns": xgb_operational_columns,
    "conditional_columns": xgb_conditional_columns,
    "target_column": target_column
}

pd.to_pickle(
    xgb_feature_datasets,
    DATA_DIR / "xgboost_feature_datasets.pkl"
)

xgb_feature_summary.to_csv(
    OUTPUT_DIR / "xgboost_feature_summary.csv",
    index=False
)

xgb_specification_summary.to_csv(
    OUTPUT_DIR / "xgboost_specification_summary.csv"
)

xgb_partition_summary.to_csv(
    OUTPUT_DIR / "xgboost_partition_summary.csv"
)

xgb_availability_checks.to_csv(
    OUTPUT_DIR / "xgboost_feature_availability_checks.csv",
    index=False
)


# 13. Final verification

print("\n" + "=" * 70)
print("FINAL XGBOOST FEATURE VERIFICATION")
print("=" * 70)

print("Calendar features:",
      len(xgb_feature_groups["Calendar"]))

print("Demand lag features:",
      len(xgb_feature_groups["Demand_Lags"]))

print("Demand rolling features:",
      len(xgb_feature_groups["Demand_Rolling"]))

print("Historical measured features:",
      len(xgb_feature_groups["Historical_Measured"]))

print("Total operational features:",
      len(xgb_operational_columns))

print("Additional conditional features:",
      len(xgb_conditional_columns))

print("Initial observations removed:",
      removed_observations)

print("Full training observations:", len(xgb_train))
print("Development observations:", len(xgb_development))
print("Validation observations:", len(xgb_validation))
print("Test observations:", len(xgb_test))

print("Operational model specifications: 4")
print("Conditional model specifications: 1")

print("Forecast origins checked:",
      len(xgb_availability_checks))

print("Leakage-free forecast origins:",
      xgb_availability_checks["Leakage_Free"].sum())

print("Missing dataset values:",
      xgb_dataset.isna().sum().sum())

print("Future measured values used in operational features: 0")
print("Test target values used for model fitting: 0")
print("Models fitted: 0")
print("Datasets and metadata saved: Yes")

print(
    f"Total execution time: "
    f"{time.time() - step59_start:.2f} seconds"
)

print("\nSTEP 59.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 194 (zero-based) =====
# Step 60.2 - XGBoost training and validation

from itertools import product

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from xgboost import XGBRegressor

step60_start = time.time()

FORECAST_HORIZON = 24
RANDOM_STATE = 42

print("=" * 70)
print("XGBOOST HYPERPARAMETER SELECTION AND VALIDATION")
print("=" * 70)

print("XGBoost version:", xgb.__version__)

# 1. Load prepared feature datasets

xgb_feature_datasets = pd.read_pickle(
    DATA_DIR / "xgboost_feature_datasets.pkl"
)

xgb_development = xgb_feature_datasets["development"]
xgb_validation = xgb_feature_datasets["validation"]

xgb_specifications = xgb_feature_datasets["specifications"]
target_column = xgb_feature_datasets["target_column"]
xgb_conditional_columns = xgb_feature_datasets["conditional_columns"]

assert len(xgb_development) == 33703
assert len(xgb_validation) == 336

assert (
    xgb_development.index.max()
    < xgb_validation.index.min()
)

assert callable(evaluate_forecast)

y_development = xgb_development[target_column]
y_validation = xgb_validation[target_column]

print("Development observations:", len(y_development))
print("Validation observations:", len(y_validation))
print("Model specifications:", len(xgb_specifications))


# 2. Define the hyperparameter search space

xgb_parameter_grid = {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.10],
    "n_estimators": [200, 500]
}

xgb_parameter_candidates = [
    dict(zip(xgb_parameter_grid.keys(), values))
    for values in product(*xgb_parameter_grid.values())
]

assert len(xgb_parameter_candidates) == 12

xgb_fixed_parameters = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": RANDOM_STATE,
    "n_jobs": 2,
    "verbosity": 0
}

total_candidates = (
    len(xgb_parameter_candidates)
    * len(xgb_specifications)
)

print("\nHYPERPARAMETER SEARCH SPACE")

display(pd.DataFrame(xgb_parameter_candidates))

print("Candidates per specification:",
      len(xgb_parameter_candidates))

print("Total planned model fits:", total_candidates)


# 3. Define a reusable block forecasting function

def predict_xgb_validation_blocks(model, features, horizon=24):
    """Generate consecutive validation forecasts using a fitted model."""

    prediction_blocks = []

    assert len(features) % horizon == 0

    for start in range(0, len(features), horizon):

        X_block = features.iloc[start:start + horizon]

        block_predictions = model.predict(X_block)

        assert len(block_predictions) == horizon

        prediction_blocks.append(
            pd.Series(
                block_predictions,
                index=X_block.index
            )
        )

    predictions = pd.concat(prediction_blocks)

    assert predictions.index.equals(features.index)
    assert np.isfinite(predictions).all()

    return predictions


# 4. Initialise result containers

xgb_search_records = []
xgb_validation_records = []
xgb_best_parameters = {}
xgb_validation_models = {}
xgb_validation_predictions = {}
xgb_daily_validation_records = []

completed_candidates = 0


# 5. Train and validate each model specification

for name, columns in xgb_specifications.items():

    model_start = time.time()

    operational = name != "XGBoost_Conditional_Measured"

    print("\n" + "=" * 70)
    print("MODEL:", name)
    print("=" * 70)

    print("Features:", len(columns))
    print("Operational:", operational)

    assert target_column not in columns

    if operational:

        assert not set(columns).intersection(
            xgb_conditional_columns
        )

    X_development = xgb_development[columns]
    X_validation = xgb_validation[columns]

    assert X_development.notna().all().all()
    assert X_validation.notna().all().all()

    best_rmse = np.inf
    best_model = None
    best_parameters = None
    best_predictions = None
    best_metrics = None
    best_fit_seconds = None

    # Evaluate every hyperparameter combination

    for candidate_id, parameters in enumerate(
        xgb_parameter_candidates,
        start=1
    ):

        candidate_start = time.time()

        model = XGBRegressor(
            **xgb_fixed_parameters,
            **parameters
        )

        # Fit using development observations only

        model.fit(
            X_development,
            y_development
        )

        predictions = predict_xgb_validation_blocks(
            model,
            X_validation,
            FORECAST_HORIZON
        )

        assert predictions.index.equals(
            y_validation.index
        )

        metrics = evaluate_forecast(
            y_validation,
            predictions
        )

        candidate_seconds = (
            time.time() - candidate_start
        )

        completed_candidates += 1

        xgb_search_records.append({
            "Model": name,
            "Operational": operational,
            "Candidate": candidate_id,
            "Features": len(columns),
            **parameters,
            **metrics,
            "Negative_Forecasts":
                int((predictions < 0).sum()),
            "Execution_Seconds": candidate_seconds
        })

        print(
            f"[{completed_candidates}/{total_candidates}] "
            f"Depth={parameters['max_depth']} | "
            f"LR={parameters['learning_rate']} | "
            f"Trees={parameters['n_estimators']} | "
            f"RMSE={metrics['RMSE']:.4f} | "
            f"{candidate_seconds:.2f}s",
            flush=True
        )

        # Select using validation RMSE only

        if metrics["RMSE"] < best_rmse:

            best_rmse = metrics["RMSE"]
            best_model = model
            best_parameters = parameters.copy()
            best_predictions = predictions.copy()
            best_metrics = metrics.copy()
            best_fit_seconds = candidate_seconds

    assert best_model is not None

    # 6. Retain the selected validation model

    xgb_best_parameters[name] = best_parameters
    xgb_validation_models[name] = best_model
    xgb_validation_predictions[name] = best_predictions

    xgb_validation_records.append({
        "Model": name,
        "Operational": operational,
        "Features": len(columns),
        "Development_Observations": len(X_development),
        "Validation_Observations": len(X_validation),
        "Forecast_Origins":
            len(X_validation) // FORECAST_HORIZON,
        **best_parameters,
        **best_metrics,
        "Negative_Forecasts":
            int((best_predictions < 0).sum()),
        "Selected_Fit_Seconds": best_fit_seconds,
        "Total_Search_Seconds":
            time.time() - model_start
    })

    # 7. Calculate daily validation accuracy

    for start in range(
        0,
        len(y_validation),
        FORECAST_HORIZON
    ):

        actual_block = y_validation.iloc[
            start:start + FORECAST_HORIZON
        ]

        predicted_block = best_predictions.iloc[
            start:start + FORECAST_HORIZON
        ]

        daily_metrics = evaluate_forecast(
            actual_block,
            predicted_block
        )

        xgb_daily_validation_records.append({
            "Model": name,
            "Operational": operational,
            "Forecast_Origin":
                actual_block.index.min()
                - pd.Timedelta(hours=1),
            "Forecast_Date":
                actual_block.index.min().normalize(),
            **daily_metrics
        })

    # 8. Save selected models and intermediate results

    best_model.save_model(
        str(MODEL_DIR / f"{name}_validation_model.json")
    )

    pd.to_pickle(
        xgb_best_parameters,
        MODEL_DIR / "xgboost_best_parameters.pkl"
    )

    pd.DataFrame(xgb_search_records).to_csv(
        OUTPUT_DIR / "xgboost_hyperparameter_search_checkpoint.csv",
        index=False
    )

    pd.DataFrame(xgb_validation_records).to_csv(
        OUTPUT_DIR / "xgboost_validation_checkpoint.csv",
        index=False
    )

    print("\nBEST HYPERPARAMETERS")
    print(best_parameters)

    print("Best validation MAE:",
          round(best_metrics["MAE"], 4))

    print("Best validation RMSE:",
          round(best_metrics["RMSE"], 4))

    print("Best model saved successfully.")


# 9. Consolidate search and validation results

xgb_search_results = pd.DataFrame(
    xgb_search_records
)

xgb_validation_results = pd.DataFrame(
    xgb_validation_records
).set_index("Model")

xgb_daily_validation_results = pd.DataFrame(
    xgb_daily_validation_records
)

assert len(xgb_search_results) == 60
assert len(xgb_validation_results) == 5
assert len(xgb_daily_validation_results) == 70

assert xgb_search_results.groupby(
    "Model"
).size().eq(12).all()

xgb_operational_validation_results = (
    xgb_validation_results.loc[
        xgb_validation_results["Operational"]
    ].sort_values("RMSE")
)

xgb_conditional_validation_results = (
    xgb_validation_results.loc[
        ~xgb_validation_results["Operational"]
    ]
)

best_operational_xgb = (
    xgb_operational_validation_results.index[0]
)

print("\n" + "=" * 70)
print("XGBOOST OPERATIONAL VALIDATION RESULTS")
print("=" * 70)

display(xgb_operational_validation_results.round(4))

print("\nCONDITIONAL VALIDATION RESULTS")

display(xgb_conditional_validation_results.round(4))


# 10. Compare incremental feature contributions

feature_comparisons = [
    (
        "Demand lags",
        "XGBoost_Calendar",
        "XGBoost_Lags"
    ),
    (
        "Demand rolling statistics",
        "XGBoost_Lags",
        "XGBoost_Rolling"
    ),
    (
        "Historical electrical measurements",
        "XGBoost_Rolling",
        "XGBoost_Historical_Measured"
    ),
    (
        "Contemporaneous measurements (conditional)",
        "XGBoost_Historical_Measured",
        "XGBoost_Conditional_Measured"
    )
]

xgb_ablation_records = []

for group, reference, enhanced in feature_comparisons:

    reference_rmse = xgb_validation_results.loc[
        reference, "RMSE"
    ]

    enhanced_rmse = xgb_validation_results.loc[
        enhanced, "RMSE"
    ]

    improvement = (
        100 * (reference_rmse - enhanced_rmse)
        / reference_rmse
    )

    xgb_ablation_records.append({
        "Added_Feature_Group": group,
        "Reference_Model": reference,
        "Enhanced_Model": enhanced,
        "Reference_RMSE": reference_rmse,
        "Enhanced_RMSE": enhanced_rmse,
        "RMSE_Reduction (%)": improvement,
        "Improved": improvement > 0,
        "Operational_Comparison":
            enhanced != "XGBoost_Conditional_Measured"
    })

xgb_validation_ablation = pd.DataFrame(
    xgb_ablation_records
)

print("\nFEATURE ABLATION RESULTS")

display(xgb_validation_ablation.round(4))


# 11. Compare against statistical validation models

matched_validation_results = pd.read_csv(
    OUTPUT_DIR / "measured_sarimax_validation_results.csv",
    index_col="Model"
)

metric_columns = [
    "MAE", "RMSE", "MAPE (%)", "sMAPE (%)"
]

validation_comparison = pd.concat([
    matched_validation_results.loc[
        [
            "SARIMA_Matched",
            "SARIMAX_Calendar_Matched",
            "SARIMAX_Historical_Measured"
        ],
        metric_columns
    ],
    xgb_operational_validation_results[metric_columns]
]).sort_values("RMSE")

print("\nOPERATIONAL VALIDATION MODEL COMPARISON")

display(validation_comparison.round(4))


# 12. Consolidate validation predictions

xgb_validation_forecasts = pd.DataFrame({
    "Actual": y_validation
})

for name, predictions in xgb_validation_predictions.items():

    assert predictions.index.equals(y_validation.index)

    xgb_validation_forecasts[name] = predictions

assert len(xgb_validation_forecasts) == 336
assert xgb_validation_forecasts.notna().all().all()


# 13. Plot operational validation accuracy

model_labels = {
    "XGBoost_Calendar": "Calendar",
    "XGBoost_Lags": "Calendar + Lags",
    "XGBoost_Rolling": "Calendar + Lags + Rolling",
    "XGBoost_Historical_Measured": "All Operational Features"
}

plot_results = (
    xgb_operational_validation_results
    .sort_values("RMSE", ascending=False)
)

fig, ax = plt.subplots(figsize=(11, 5))

bars = ax.barh(
    [model_labels[name] for name in plot_results.index],
    plot_results["RMSE"],
    color="steelblue"
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=5
)

sarima_validation_rmse = matched_validation_results.loc[
    "SARIMA_Matched", "RMSE"
]

ax.axvline(
    sarima_validation_rmse,
    color="darkred",
    linestyle="--",
    label=f"SARIMA validation RMSE: {sarima_validation_rmse:.4f}"
)

ax.set_xlim(
    0,
    max(
        plot_results["RMSE"].max(),
        sarima_validation_rmse
    ) * 1.20
)

ax.set_title(
    "XGBoost Operational Validation Performance",
    fontweight="bold"
)

ax.set_xlabel("RMSE (kW)")
ax.grid(axis="x", alpha=0.2)
ax.legend()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_validation_model_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 14. Plot validation forecasts

fig, axes = plt.subplots(
    5, 1,
    figsize=(17, 15),
    sharex=True
)

for ax, name in zip(axes, xgb_specifications.keys()):

    ax.plot(
        y_validation.index,
        y_validation,
        color="black",
        linewidth=1,
        label="Actual"
    )

    ax.plot(
        xgb_validation_predictions[name].index,
        xgb_validation_predictions[name],
        color="steelblue",
        linewidth=1.2,
        label="Forecast"
    )

    rmse = xgb_validation_results.loc[name, "RMSE"]

    conditional_label = (
        " (Conditional only)"
        if name == "XGBoost_Conditional_Measured"
        else ""
    )

    ax.set_title(
        f"{name}{conditional_label} | "
        f"RMSE: {rmse:.4f} kW"
    )

    ax.set_ylabel("Demand (kW)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")

axes[-1].set_xlabel("Date")

fig.suptitle(
    "XGBoost Rolling 24-Hour Validation Forecasts",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig(
    FIGURE_DIR / "xgboost_validation_forecasts.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 15. Save final validation outputs

xgb_search_results.to_csv(
    OUTPUT_DIR / "xgboost_hyperparameter_search.csv",
    index=False
)

xgb_validation_results.to_csv(
    OUTPUT_DIR / "xgboost_validation_results.csv"
)

xgb_daily_validation_results.to_csv(
    OUTPUT_DIR / "xgboost_daily_validation_results.csv",
    index=False
)

xgb_validation_ablation.to_csv(
    OUTPUT_DIR / "xgboost_validation_ablation.csv",
    index=False
)

validation_comparison.to_csv(
    OUTPUT_DIR / "xgboost_validation_comparison.csv"
)

xgb_validation_forecasts.to_csv(
    OUTPUT_DIR / "xgboost_validation_forecasts.csv"
)

pd.to_pickle(
    xgb_validation_predictions,
    OUTPUT_DIR / "xgboost_validation_predictions.pkl"
)

pd.to_pickle(
    xgb_fixed_parameters,
    MODEL_DIR / "xgboost_fixed_parameters.pkl"
)


# 16. Final verification

assert len(xgb_operational_validation_results) == 4
assert len(xgb_conditional_validation_results) == 1

assert best_operational_xgb != "XGBoost_Conditional_Measured"

print("\n" + "=" * 70)
print("FINAL XGBOOST VALIDATION VERIFICATION")
print("=" * 70)

print("Hyperparameter candidates per model:",
      len(xgb_parameter_candidates))

print("Total candidates evaluated:",
      len(xgb_search_results))

print("Selected validation models:",
      len(xgb_validation_models))

print("Operational models:",
      len(xgb_operational_validation_results))

print("Conditional models:",
      len(xgb_conditional_validation_results))

print("Development observations per model:",
      len(xgb_development))

print("Validation observations per model:",
      len(xgb_validation))

print("Selected-model validation forecast origins:",
      len(xgb_daily_validation_results))

print(
    "Total selected-model validation forecasts:",
    sum(
        len(p)
        for p in xgb_validation_predictions.values()
    )
)

print(
    "Missing validation forecasts:",
    xgb_validation_forecasts.isna().sum().sum()
)

print(
    "Negative validation forecasts:",
    sum(
        int((p < 0).sum())
        for p in xgb_validation_predictions.values()
    )
)

print("Best operational XGBoost:", best_operational_xgb)

print(
    "Best operational XGBoost validation RMSE:",
    round(
        xgb_validation_results.loc[
            best_operational_xgb, "RMSE"
        ],
        4
    )
)

print("Model selection criterion: Validation RMSE")
print("Conditional model excluded from operational ranking: Yes")
print("Test observations used for fitting: 0")
print("Test forecasts generated: 0")
print("Selected models and results saved: Yes")

print(
    f"Total execution time: "
    f"{time.time() - step60_start:.2f} seconds"
)

print("\nSTEP 60.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 197 (zero-based) =====
# Step 61.2 - Full-training XGBoost estimation
# and feature importance analysis

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from matplotlib.patches import Patch

step61_start = time.time()

print("=" * 70)
print("FULL-TRAINING XGBOOST ESTIMATION")
print("=" * 70)


# 1. Load datasets and selected hyperparameters

xgb_feature_datasets = pd.read_pickle(
    DATA_DIR / "xgboost_feature_datasets.pkl"
)

xgb_development = xgb_feature_datasets["development"]
xgb_validation = xgb_feature_datasets["validation"]

xgb_specifications = xgb_feature_datasets["specifications"]
target_column = xgb_feature_datasets["target_column"]
xgb_conditional_columns = xgb_feature_datasets["conditional_columns"]

xgb_best_parameters = pd.read_pickle(
    MODEL_DIR / "xgboost_best_parameters.pkl"
)

xgb_fixed_parameters = pd.read_pickle(
    MODEL_DIR / "xgboost_fixed_parameters.pkl"
)

xgb_validation_results = pd.read_csv(
    OUTPUT_DIR / "xgboost_validation_results.csv",
    index_col="Model"
)


# 2. Reconstruct the complete training dataset

xgb_full_train = pd.concat([
    xgb_development,
    xgb_validation
]).sort_index()

assert len(xgb_development) == 33703
assert len(xgb_validation) == TEST_HOURS
assert len(xgb_full_train) == 34039

assert xgb_full_train.index.is_unique
assert xgb_full_train.index.is_monotonic_increasing
assert xgb_full_train.notna().all().all()

assert (
    xgb_development.index.max()
    < xgb_validation.index.min()
)

# Verify the training boundary against the test partition

assert (
    xgb_full_train.index.max()
    < xgb_feature_datasets["test"].index.min()
)

pd.testing.assert_frame_equal(
    xgb_full_train,
    xgb_feature_datasets["train"]
)

assert len(xgb_specifications) == 5

assert set(xgb_best_parameters) == set(
    xgb_specifications
)

y_xgb_full_train = xgb_full_train[target_column]

print("Development observations:", len(xgb_development))
print("Validation observations:", len(xgb_validation))
print("Full-training observations:", len(xgb_full_train))
print("Training start:", xgb_full_train.index.min())
print("Training end:", xgb_full_train.index.max())

print(
    "Missing training values:",
    xgb_full_train.isna().sum().sum()
)

print("Training and test separation: Passed")


# 3. Check compatibility with existing final models

metadata_path = (
    MODEL_DIR / "xgboost_final_model_metadata.pkl"
)

if metadata_path.exists():

    previous_metadata = pd.read_pickle(metadata_path)

    assert (
        previous_metadata["selected_parameters"]
        == xgb_best_parameters
    ), "Selected hyperparameters differ from previous final models."

    assert (
        previous_metadata["fixed_parameters"]
        == xgb_fixed_parameters
    ), "Fixed hyperparameters differ from previous final models."

    assert (
        previous_metadata["specifications"]
        == xgb_specifications
    ), "Feature specifications differ from previous final models."

    print("Existing final model configuration: Matched")

else:

    print("No previous final model metadata found.")
    print("Proceeding with initial full-training estimation.")


# 4. Define feature groups

calendar_group = set(
    xgb_specifications["XGBoost_Calendar"]
)

lag_group = (
    set(xgb_specifications["XGBoost_Lags"])
    - calendar_group
)

rolling_group = (
    set(xgb_specifications["XGBoost_Rolling"])
    - set(xgb_specifications["XGBoost_Lags"])
)

historical_group = (
    set(xgb_specifications["XGBoost_Historical_Measured"])
    - set(xgb_specifications["XGBoost_Rolling"])
)

conditional_group = set(xgb_conditional_columns)

feature_groups = {
    "Calendar": calendar_group,
    "Demand Lags": lag_group,
    "Demand Rolling Statistics": rolling_group,
    "Historical Electrical Measurements": historical_group,
    "Contemporaneous Measurements": conditional_group
}

expected_group_sizes = [11, 7, 12, 18, 3]

assert [
    len(features)
    for features in feature_groups.values()
] == expected_group_sizes

feature_group_lookup = {}

for group, features in feature_groups.items():

    for feature in features:

        assert feature not in feature_group_lookup

        feature_group_lookup[feature] = group

assert len(feature_group_lookup) == 51

print("\nFEATURE GROUP VERIFICATION")

display(pd.DataFrame({
    "Feature_Group": list(feature_groups.keys()),
    "Features": [
        len(features)
        for features in feature_groups.values()
    ]
}))


# 5. Define a reusable feature importance function

def extract_xgb_importance(
    model,
    model_name,
    columns,
    operational,
    group_lookup
):
    """Extract and normalise XGBoost feature importance."""

    booster = model.get_booster()

    gain_scores = booster.get_score(
        importance_type="gain"
    )

    total_gain_scores = booster.get_score(
        importance_type="total_gain"
    )

    split_scores = booster.get_score(
        importance_type="weight"
    )

    total_gain = sum(total_gain_scores.values())

    assert total_gain > 0

    records = []

    for feature in columns:

        feature_total_gain = total_gain_scores.get(
            feature, 0.0
        )

        records.append({
            "Model": model_name,
            "Operational": operational,
            "Feature": feature,
            "Feature_Group": group_lookup[feature],
            "Average_Gain": gain_scores.get(feature, 0.0),
            "Total_Gain": feature_total_gain,
            "Importance (%)":
                100 * feature_total_gain / total_gain,
            "Split_Count":
                int(split_scores.get(feature, 0)),
            "Used_In_Model": feature in split_scores
        })

    importance = pd.DataFrame(records).sort_values(
        "Importance (%)",
        ascending=False
    )

    assert np.isclose(
        importance["Importance (%)"].sum(),
        100
    )

    return importance


# 6. Initialise result containers

xgb_final_models = {}
xgb_final_records = []
xgb_importance_records = []


# 7. Estimate all five selected specifications

for name, columns in xgb_specifications.items():

    model_start = time.time()

    operational = (
        name != "XGBoost_Conditional_Measured"
    )

    print("\n" + "=" * 70)
    print("MODEL:", name)
    print("=" * 70)

    assert target_column not in columns
    assert len(columns) == len(set(columns))

    if operational:

        assert not set(columns).intersection(
            conditional_group
        )

    X_full_train = xgb_full_train[columns]

    assert np.isfinite(
        X_full_train.to_numpy(dtype=float)
    ).all()

    assert np.isfinite(
        y_xgb_full_train.to_numpy(dtype=float)
    ).all()

    selected_parameters = xgb_best_parameters[name]

    # Confirm the parameters selected during validation

    for parameter, value in selected_parameters.items():

        assert np.isclose(
            value,
            xgb_validation_results.loc[name, parameter]
        )

    print("Training observations:", len(X_full_train))
    print("Features:", len(columns))
    print("Operational:", operational)
    print("Selected hyperparameters:", selected_parameters)

    # Fit using the complete training partition only

    model = XGBRegressor(
        **xgb_fixed_parameters,
        **selected_parameters
    )

    fit_start = time.time()

    model.fit(
        X_full_train,
        y_xgb_full_train
    )

    fit_seconds = time.time() - fit_start

    xgb_final_models[name] = model

    booster = model.get_booster()

    assert booster.feature_names == list(columns)

    assert booster.num_boosted_rounds() == (
        selected_parameters["n_estimators"]
    )

    # Calculate descriptive in-sample training errors

    training_predictions = model.predict(
        X_full_train
    )

    assert len(training_predictions) == len(xgb_full_train)
    assert np.isfinite(training_predictions).all()

    training_metrics = evaluate_forecast(
        y_xgb_full_train,
        training_predictions
    )

    training_mae = training_metrics["MAE"]
    training_rmse = training_metrics["RMSE"]

    validation_rmse = xgb_validation_results.loc[
        name, "RMSE"
    ]

    # Extract individual feature importance

    model_importance = extract_xgb_importance(
        model,
        name,
        columns,
        operational,
        feature_group_lookup
    )

    xgb_importance_records.extend(
        model_importance.to_dict("records")
    )

    used_features = int(
        model_importance["Used_In_Model"].sum()
    )

    # Save and verify the fitted model

    model_path = (
        MODEL_DIR / f"{name}_final_model.json"
    )

    model.save_model(str(model_path))

    restored_model = XGBRegressor()

    restored_model.load_model(str(model_path))

    verification_predictions = restored_model.predict(
        X_full_train.iloc[:FORECAST_HORIZON]
    )

    np.testing.assert_allclose(
        verification_predictions,
        training_predictions[:FORECAST_HORIZON],
        rtol=1e-6,
        atol=1e-6
    )

    model_importance.to_csv(
        OUTPUT_DIR / f"{name}_feature_importance.csv",
        index=False
    )

    xgb_final_records.append({
        "Model": name,
        "Operational": operational,
        "Training_Observations": len(X_full_train),
        "Features": len(columns),
        "Used_Features": used_features,
        **selected_parameters,
        "Training_MAE": training_mae,
        "Training_RMSE": training_rmse,
        "Validation_RMSE": validation_rmse,
        "Negative_Training_Predictions":
            int((training_predictions < 0).sum()),
        "Fit_Seconds": fit_seconds,
        "Model_File_Size_MB":
            model_path.stat().st_size / (1024 ** 2),
        "Saved_Model_Verified": True
    })

    # Save progress after each completed model

    pd.DataFrame(xgb_final_records).to_csv(
        OUTPUT_DIR / "xgboost_final_training_checkpoint.csv",
        index=False
    )

    print("Training MAE:", round(training_mae, 4))
    print("Training RMSE:", round(training_rmse, 4))

    print(
        "Previous validation RMSE:",
        round(validation_rmse, 4)
    )

    print("Features used:", used_features)
    print("Fit time:", round(fit_seconds, 2), "seconds")

    print("\nTOP 10 FEATURES")

    display(
        model_importance[
            [
                "Feature",
                "Feature_Group",
                "Importance (%)",
                "Split_Count"
            ]
        ].head(10).round(4)
    )

    print("Model saved and restoration verified.")

    print(
        "Total model execution time:",
        round(time.time() - model_start, 2),
        "seconds"
    )


# 8. Consolidate final training results

xgb_final_training_results = pd.DataFrame(
    xgb_final_records
).set_index("Model")

xgb_feature_importance = pd.DataFrame(
    xgb_importance_records
)

xgb_feature_importance["Rank"] = (
    xgb_feature_importance.groupby("Model")[
        "Importance (%)"
    ].rank(
        method="min",
        ascending=False
    ).astype(int)
)

xgb_feature_importance = (
    xgb_feature_importance.sort_values(
        ["Model", "Rank"]
    )
)

assert len(xgb_final_training_results) == 5
assert len(xgb_feature_importance) == 158

assert np.allclose(
    xgb_feature_importance.groupby("Model")[
        "Importance (%)"
    ].sum(),
    100
)

print("\n" + "=" * 70)
print("FINAL XGBOOST TRAINING SUMMARY")
print("=" * 70)

display(xgb_final_training_results.round(4))


# 9. Aggregate importance by feature group

xgb_group_importance = (
    xgb_feature_importance.groupby(
        ["Model", "Operational", "Feature_Group"],
        as_index=False
    ).agg({
        "Importance (%)": "sum",
        "Total_Gain": "sum",
        "Split_Count": "sum",
        "Used_In_Model": "sum"
    })
)

xgb_group_importance = xgb_group_importance.rename(
    columns={
        "Used_In_Model": "Used_Features"
    }
)

xgb_group_importance_table = (
    xgb_group_importance.pivot(
        index="Model",
        columns="Feature_Group",
        values="Importance (%)"
    ).fillna(0)
)

xgb_group_importance_table = (
    xgb_group_importance_table.reindex(
        index=list(xgb_specifications.keys()),
        columns=list(feature_groups.keys()),
        fill_value=0
    )
)

assert np.allclose(
    xgb_group_importance_table.sum(axis=1),
    100
)

print("\nFEATURE GROUP IMPORTANCE (%)")

display(xgb_group_importance_table.round(4))


# 10. Retain the validation-selected operational model

best_operational_xgb = (
    xgb_validation_results.loc[
        xgb_validation_results["Operational"]
    ].sort_values("RMSE").index[0]
)

assert best_operational_xgb != "XGBoost_Conditional_Measured"

best_xgb_importance = (
    xgb_feature_importance.loc[
        xgb_feature_importance["Model"]
        == best_operational_xgb
    ].sort_values(
        "Importance (%)",
        ascending=False
    )
)

print("\nVALIDATION-SELECTED OPERATIONAL MODEL")
print("Model:", best_operational_xgb)

display(
    best_xgb_importance[
        [
            "Rank",
            "Feature",
            "Feature_Group",
            "Importance (%)"
        ]
    ].head(15).round(4)
)


# 11. Configure feature importance plots

group_colors = {
    "Calendar": "#4C78A8",
    "Demand Lags": "#F58518",
    "Demand Rolling Statistics": "#54A24B",
    "Historical Electrical Measurements": "#B279A2",
    "Contemporaneous Measurements": "#E45756"
}

model_labels = {
    "XGBoost_Calendar": "Calendar",
    "XGBoost_Lags": "Calendar + Lags",
    "XGBoost_Rolling": "Calendar + Lags + Rolling",
    "XGBoost_Historical_Measured":
        "All Operational Features",
    "XGBoost_Conditional_Measured":
        "Conditional Measurements (Conditional only)"
}


def plot_xgb_importance(ax, importance, title, top_n=10):
    """Plot the most important features using group colours."""

    top_features = (
        importance.nlargest(
            top_n, "Importance (%)"
        ).sort_values("Importance (%)")
    )

    bars = ax.barh(
        top_features["Feature"],
        top_features["Importance (%)"],
        color=[
            group_colors[group]
            for group in top_features["Feature_Group"]
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=8
    )

    ax.set_xlim(
        0,
        top_features["Importance (%)"].max() * 1.22
    )

    ax.set_title(title)
    ax.set_xlabel("Normalised Total Gain (%)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.2)


# 12. Plot individual feature importance

fig, axes = plt.subplots(
    3, 2,
    figsize=(18, 17)
)

axes = axes.flatten()

for ax, name in zip(
    axes,
    xgb_specifications.keys()
):

    model_importance = xgb_feature_importance.loc[
        xgb_feature_importance["Model"] == name
    ]

    plot_xgb_importance(
        ax,
        model_importance,
        model_labels[name],
        top_n=10
    )

axes[-1].axis("off")

legend_handles = [
    Patch(color=color, label=group)
    for group, color in group_colors.items()
]

axes[-1].legend(
    handles=legend_handles,
    loc="center",
    fontsize=12,
    title="Feature Groups"
)

fig.suptitle(
    "XGBoost Feature Importance — Top 10 Predictors",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig(
    FIGURE_DIR / "xgboost_individual_feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 13. Plot aggregated feature group importance

fig, ax = plt.subplots(figsize=(13, 6))

plot_group_importance = (
    xgb_group_importance_table.copy()
)

plot_group_importance.index = [
    model_labels[name]
    for name in plot_group_importance.index
]

plot_group_importance.plot(
    kind="barh",
    stacked=True,
    ax=ax,
    color=[
        group_colors[group]
        for group in plot_group_importance.columns
    ],
    width=0.65
)

ax.set_xlim(0, 100)
ax.invert_yaxis()

ax.set_xlabel("Normalised Total Gain (%)")

ax.set_title(
    "XGBoost Feature Group Importance",
    fontweight="bold"
)

ax.legend(
    title="Feature Group",
    bbox_to_anchor=(0.5, -0.15),
    loc="upper center",
    ncol=2
)

ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_feature_group_importance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 14. Plot the selected operational model

fig, ax = plt.subplots(figsize=(12, 8))

plot_xgb_importance(
    ax,
    best_xgb_importance,
    "Selected Operational XGBoost Model\n"
    + model_labels[best_operational_xgb],
    top_n=15
)

selected_groups = set(
    best_xgb_importance["Feature_Group"]
)

ax.legend(
    handles=[
        Patch(color=color, label=group)
        for group, color in group_colors.items()
        if group in selected_groups
    ],
    loc="lower right"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_selected_model_importance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# 15. Save consolidated results

xgb_final_training_results.to_csv(
    OUTPUT_DIR / "xgboost_final_training_results.csv"
)

xgb_feature_importance.to_csv(
    OUTPUT_DIR / "xgboost_feature_importance.csv",
    index=False
)

xgb_group_importance.to_csv(
    OUTPUT_DIR / "xgboost_group_importance.csv",
    index=False
)

xgb_group_importance_table.to_csv(
    OUTPUT_DIR / "xgboost_group_importance_summary.csv"
)

best_xgb_importance.to_csv(
    OUTPUT_DIR / "xgboost_selected_model_importance.csv",
    index=False
)

pd.to_pickle(
    {
        "selected_operational_model": best_operational_xgb,
        "specifications": xgb_specifications,
        "selected_parameters": xgb_best_parameters,
        "fixed_parameters": xgb_fixed_parameters,
        "feature_groups": feature_groups,
        "training_observations": len(xgb_full_train),
        "training_start": xgb_full_train.index.min(),
        "training_end": xgb_full_train.index.max()
    },
    MODEL_DIR / "xgboost_final_model_metadata.pkl"
)


# 16. Final verification

assert len(xgb_final_models) == 5

assert xgb_final_training_results[
    "Saved_Model_Verified"
].all()

assert xgb_final_training_results[
    "Training_Observations"
].eq(len(xgb_full_train)).all()

print("\n" + "=" * 70)
print("FINAL XGBOOST ESTIMATION VERIFICATION")
print("=" * 70)

print("Models fitted:", len(xgb_final_models))

print(
    "Operational models:",
    int(xgb_final_training_results["Operational"].sum())
)

print(
    "Conditional models:",
    int((~xgb_final_training_results["Operational"]).sum())
)

print(
    "Training observations per model:",
    len(xgb_full_train)
)

print("Additional hyperparameter searches: 0")
print("Selected validation hyperparameters unchanged: Yes")

print(
    "Feature importance records:",
    len(xgb_feature_importance)
)

print(
    "Saved models verified:",
    int(
        xgb_final_training_results[
            "Saved_Model_Verified"
        ].sum()
    )
)

print(
    "Negative training predictions:",
    xgb_final_training_results[
        "Negative_Training_Predictions"
    ].sum()
)

print("Feature importance normalised: Yes")
print("Test observations used for fitting: 0")
print("Test forecasts generated: 0")

print(
    "Selected operational XGBoost:",
    best_operational_xgb
)

print("Models, tables and figures saved: Yes")

print(
    f"Total execution time: "
    f"{time.time() - step61_start:.2f} seconds"
)

print("\nSTEP 61.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 200 (zero-based) =====
# Step 62.2 - Rolling 24-hour XGBoost test forecasting

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBRegressor

step62_start = time.time()

print("=" * 70)
print("ROLLING 24-HOUR XGBOOST TEST FORECASTING")
print("=" * 70)

# 1. Restore datasets and model metadata

xgb_feature_datasets = pd.read_pickle(
    DATA_DIR / "xgboost_feature_datasets.pkl"
)

xgb_final_metadata = pd.read_pickle(
    MODEL_DIR / "xgboost_final_model_metadata.pkl"
)

xgb_test = xgb_feature_datasets["test"].copy()
xgb_specifications = xgb_final_metadata["specifications"]
target_column = xgb_feature_datasets["target_column"]
xgb_conditional_columns = xgb_feature_datasets["conditional_columns"]

best_operational_xgb = xgb_final_metadata[
    "selected_operational_model"
]

y_xgb_test = xgb_test[target_column].copy()

reference_test = pd.read_pickle(DATA_DIR / "test_dataset.pkl")

assert len(xgb_test) == TEST_HOURS
assert len(xgb_test) % FORECAST_HORIZON == 0
assert xgb_test.index.is_unique
assert xgb_test.index.is_monotonic_increasing
assert xgb_test.notna().all().all()
assert xgb_test.index.equals(reference_test.index)

assert xgb_final_metadata["training_end"] < xgb_test.index.min()

assert xgb_test.index.equals(
    pd.date_range(
        start=xgb_test.index.min(),
        periods=len(xgb_test),
        freq="h"
    )
)

forecast_origins = len(xgb_test) // FORECAST_HORIZON

print("Test observations:", len(xgb_test))
print("Test start:", xgb_test.index.min())
print("Test end:", xgb_test.index.max())
print("Forecast horizon:", FORECAST_HORIZON)
print("Daily forecast origins:", forecast_origins)
print("Selected operational XGBoost:", best_operational_xgb)

# Use the shared forecast evaluation function

assert callable(evaluate_forecast)

# 2. Restore all five trained models

xgb_final_models = {}

for name, columns in xgb_specifications.items():

    model_path = MODEL_DIR / f"{name}_final_model.json"

    assert model_path.exists(), f"Missing saved model: {model_path}"

    model = XGBRegressor()
    model.load_model(str(model_path))

    assert model.get_booster().feature_names == list(columns)

    assert model.get_booster().num_boosted_rounds() == (
        xgb_final_metadata["selected_parameters"][name]["n_estimators"]
    )

    xgb_final_models[name] = model

    print(f"Restored: {name}")

assert len(xgb_final_models) == 5

# 3. Verify operational feature availability

measured_train = pd.read_pickle(
    DATA_DIR / "measured_train_clean.pkl"
)

measured_test = pd.read_pickle(
    DATA_DIR / "measured_test.pkl"
)

xgb_measured_history = pd.concat(
    [measured_train, measured_test]
).sort_index().asfreq("h")

operational_columns = xgb_feature_datasets["operational_columns"]

assert not set(operational_columns).intersection(
    xgb_conditional_columns
)

verified_origins = set()

# Reconstruct each forecast block using only information
# available at its forecast origin.

for start in range(0, len(xgb_test), FORECAST_HORIZON):

    block_index = xgb_test.index[
        start:start + FORECAST_HORIZON
    ]

    origin = block_index.min() - pd.Timedelta(hours=1)

    available_history = xgb_measured_history.loc[
        :block_index.max()
    ].copy()

    available_history.loc[
        available_history.index > origin, :
    ] = np.nan

    reconstructed_features, _ = create_xgboost_features(
        available_history
    )

    reconstructed_block = reconstructed_features.loc[
        block_index, operational_columns
    ]

    expected_block = xgb_test.loc[
        block_index, operational_columns
    ]

    np.testing.assert_allclose(
        reconstructed_block.to_numpy(dtype=float),
        expected_block.to_numpy(dtype=float),
        rtol=1e-8,
        atol=1e-8
    )

    verified_origins.add(origin)

assert len(verified_origins) == forecast_origins

print(
    "Independent feature availability checks:",
    f"{len(verified_origins)}/{forecast_origins} passed"
)

# 4. Initialise forecasting containers

xgb_test_predictions = {}
xgb_test_records = []
xgb_daily_test_records = []
xgb_hourly_test_records = []
xgb_test_availability_records = []

# 5. Generate rolling 24-hour test forecasts

for name, columns in xgb_specifications.items():

    model_start = time.time()

    operational = name != "XGBoost_Conditional_Measured"

    print("\n" + "=" * 70)
    print("MODEL:", name)
    print("=" * 70)

    assert target_column not in columns

    conditional_features_present = bool(
        set(columns).intersection(xgb_conditional_columns)
    )

    if operational:
        assert not conditional_features_present
        assert set(columns).issubset(operational_columns)

    X_test_model = xgb_test[columns].copy()

    assert np.isfinite(
        X_test_model.to_numpy(dtype=float)
    ).all()

    prediction_blocks = []

    for start in range(0, len(xgb_test), FORECAST_HORIZON):

        end = start + FORECAST_HORIZON

        X_block = X_test_model.iloc[start:end]
        actual_block = y_xgb_test.iloc[start:end]

        forecast_origin = (
            X_block.index.min() - pd.Timedelta(hours=1)
        )

        assert len(X_block) == FORECAST_HORIZON
        assert X_block.index.equals(actual_block.index)

        assert X_block.index.min() == (
            forecast_origin + pd.Timedelta(hours=1)
        )

        assert X_block.index.max() == (
            forecast_origin
            + pd.Timedelta(hours=FORECAST_HORIZON)
        )

        # Historical predictors use shifts of at least 24 hours.

        latest_historical_source = (
            X_block.index.max() - pd.Timedelta(hours=24)
        )

        assert latest_historical_source <= forecast_origin

        availability_passed = (
            operational
            and not conditional_features_present
            and forecast_origin in verified_origins
        )

        if operational:
            assert availability_passed

        xgb_test_availability_records.append({
            "Model": name,
            "Operational": operational,
            "Forecast_Origin": forecast_origin,
            "Forecast_Start": X_block.index.min(),
            "Forecast_End": X_block.index.max(),
            "Latest_Permitted_Historical_Source":
                latest_historical_source,
            "Conditional_Features_Present":
                conditional_features_present,
            "Operational_Availability_Passed":
                availability_passed
        })

        # Predict using the saved model without retraining.

        block_predictions = pd.Series(
            xgb_final_models[name].predict(X_block),
            index=X_block.index,
            name=name
        )

        assert len(block_predictions) == FORECAST_HORIZON
        assert np.isfinite(block_predictions).all()

        prediction_blocks.append(block_predictions)

        daily_metrics = evaluate_forecast(
            actual_block, block_predictions
        )

        xgb_daily_test_records.append({
            "Model": name,
            "Operational": operational,
            "Forecast_Origin": forecast_origin,
            "Forecast_Date": actual_block.index.min().normalize(),
            **daily_metrics
        })

        for horizon, timestamp in enumerate(
            actual_block.index, start=1
        ):

            actual_value = float(actual_block.loc[timestamp])
            forecast_value = float(block_predictions.loc[timestamp])

            error = actual_value - forecast_value

            xgb_hourly_test_records.append({
                "Model": name,
                "Operational": operational,
                "Forecast_Origin": forecast_origin,
                "Datetime": timestamp,
                "Horizon": horizon,
                "Actual": actual_value,
                "Forecast": forecast_value,
                "Error": error,
                "Absolute_Error": abs(error),
                "Squared_Error": error ** 2
            })

    predictions = pd.concat(prediction_blocks)

    assert len(predictions) == len(y_xgb_test)
    assert predictions.index.equals(y_xgb_test.index)
    assert np.isfinite(predictions).all()

    xgb_test_predictions[name] = predictions

    metrics = evaluate_forecast(y_xgb_test, predictions)

    xgb_test_records.append({
        "Model": name,
        "Operational": operational,
        "Features": len(columns),
        "Training_Observations":
            xgb_final_metadata["training_observations"],
        "Test_Observations": len(predictions),
        "Forecast_Origins": len(prediction_blocks),
        **metrics,
        "Mean_Error": float((y_xgb_test - predictions).mean()),
        "Minimum_Forecast": predictions.min(),
        "Maximum_Forecast": predictions.max(),
        "Negative_Forecasts": int((predictions < 0).sum()),
        "Execution_Seconds": time.time() - model_start
    })

    print("Operational:", operational)
    print("Features:", len(columns))
    print("Forecast origins:", len(prediction_blocks))
    print("Test forecasts:", len(predictions))

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("Negative forecasts:", int((predictions < 0).sum()))

# 6. Consolidate test results

xgb_test_results = pd.DataFrame(
    xgb_test_records
).set_index("Model")

xgb_daily_test_results = pd.DataFrame(xgb_daily_test_records)
xgb_hourly_test_results = pd.DataFrame(xgb_hourly_test_records)
xgb_test_availability = pd.DataFrame(xgb_test_availability_records)

xgb_test_forecasts = pd.DataFrame({"Actual": y_xgb_test})

for name, predictions in xgb_test_predictions.items():
    xgb_test_forecasts[name] = predictions

number_of_models = len(xgb_specifications)

assert len(xgb_test_results) == number_of_models

assert len(xgb_daily_test_results) == (
    number_of_models * forecast_origins
)

assert len(xgb_hourly_test_results) == (
    number_of_models * len(xgb_test)
)

assert len(xgb_test_forecasts) == len(xgb_test)
assert xgb_test_forecasts.notna().all().all()

assert xgb_test_availability.loc[
    xgb_test_availability["Operational"],
    "Operational_Availability_Passed"
].all()

xgb_operational_test_results = xgb_test_results.loc[
    xgb_test_results["Operational"]
].sort_values("RMSE")

xgb_conditional_test_results = xgb_test_results.loc[
    ~xgb_test_results["Operational"]
]

assert len(xgb_operational_test_results) == 4
assert len(xgb_conditional_test_results) == 1

assert best_operational_xgb in xgb_operational_test_results.index

# Check existing forecasts before replacing saved outputs.

previous_predictions_path = (
    OUTPUT_DIR / "xgboost_test_predictions.pkl"
)

previous_forecasts_verified = False

if previous_predictions_path.exists():

    previous_xgb_predictions = pd.read_pickle(
        previous_predictions_path
    )

    for name, predictions in xgb_test_predictions.items():

        previous = previous_xgb_predictions[name]

        assert predictions.index.equals(previous.index)

        np.testing.assert_allclose(
            predictions.to_numpy(),
            previous.to_numpy(),
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"Previous forecasts differ for {name}"
        )

    previous_forecasts_verified = True

    print("\nExisting XGBoost forecasts: Matched")

else:

    print("\nNo previous XGBoost forecasts available for comparison.")

print("\n" + "=" * 70)
print("OPERATIONAL XGBOOST TEST RESULTS")
print("=" * 70)

display(xgb_operational_test_results.round(4))

print("\nCONDITIONAL XGBOOST TEST RESULTS")

display(xgb_conditional_test_results.round(4))

# 7. Compare validation and test performance

xgb_validation_results = pd.read_csv(
    OUTPUT_DIR / "xgboost_validation_results.csv",
    index_col="Model"
)

xgb_validation_test_comparison = pd.DataFrame({
    "Operational": xgb_test_results["Operational"],
    "Validation_RMSE": xgb_validation_results["RMSE"],
    "Test_RMSE": xgb_test_results["RMSE"]
})

assert xgb_validation_test_comparison.notna().all().all()

xgb_validation_test_comparison["RMSE_Change (%)"] = (
    100 * (
        xgb_validation_test_comparison["Test_RMSE"]
        - xgb_validation_test_comparison["Validation_RMSE"]
    )
    / xgb_validation_test_comparison["Validation_RMSE"]
)

print("\nVALIDATION AND TEST PERFORMANCE")

display(xgb_validation_test_comparison.round(4))

# 8. Evaluate incremental feature contributions

feature_comparisons = [
    (
        "Demand lags",
        "XGBoost_Calendar",
        "XGBoost_Lags"
    ),
    (
        "Demand rolling statistics",
        "XGBoost_Lags",
        "XGBoost_Rolling"
    ),
    (
        "Historical electrical measurements",
        "XGBoost_Rolling",
        "XGBoost_Historical_Measured"
    ),
    (
        "Contemporaneous measurements (conditional)",
        "XGBoost_Historical_Measured",
        "XGBoost_Conditional_Measured"
    )
]

xgb_test_ablation_records = []

for group, reference, enhanced in feature_comparisons:

    reference_rmse = xgb_test_results.loc[reference, "RMSE"]
    enhanced_rmse = xgb_test_results.loc[enhanced, "RMSE"]

    reduction = (
        100 * (reference_rmse - enhanced_rmse) / reference_rmse
    )

    xgb_test_ablation_records.append({
        "Added_Feature_Group": group,
        "Reference_Model": reference,
        "Enhanced_Model": enhanced,
        "Reference_RMSE": reference_rmse,
        "Enhanced_RMSE": enhanced_rmse,
        "RMSE_Reduction (%)": reduction,
        "Improved": reduction > 0,
        "Operational_Comparison":
            enhanced != "XGBoost_Conditional_Measured"
    })

xgb_test_ablation = pd.DataFrame(xgb_test_ablation_records)

print("\nTEST FEATURE ABLATION RESULTS")

display(xgb_test_ablation.round(4))

# 9. Restore previous model comparison results

forecast_results = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results = pd.read_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

assert forecast_results.index.equals(y_xgb_test.index)

np.testing.assert_allclose(
    forecast_results["Actual"].to_numpy(),
    y_xgb_test.to_numpy()
)

metric_columns = ["MAE", "RMSE", "MAPE (%)", "sMAPE (%)"]

# Add operational XGBoost models only.

for name in xgb_operational_test_results.index:

    forecast_results[name] = xgb_test_predictions[name]

    model_results.loc[name, metric_columns] = (
        xgb_test_results.loc[name, metric_columns]
    )

# Keep conditional models out of operational rankings.

conditional_model_names = [
    name for name in model_results.index
    if "conditional" in str(name).lower()
]

model_results = model_results.drop(
    index=conditional_model_names,
    errors="ignore"
)

conditional_forecast_columns = [
    name for name in forecast_results.columns
    if "conditional" in str(name).lower()
]

forecast_results = forecast_results.drop(
    columns=conditional_forecast_columns,
    errors="ignore"
)

model_results = model_results.sort_values("RMSE")

assert forecast_results.notna().all().all()

assert set(forecast_results.columns) - {"Actual"} == (
    set(model_results.index)
)

assert not any(
    "conditional" in str(name).lower()
    for name in model_results.index
)

print("\n" + "=" * 70)
print("OVERALL OPERATIONAL MODEL COMPARISON")
print("=" * 70)

display(model_results[metric_columns].round(4))

# 10. Compare XGBoost with reference models

reference_models = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "SARIMA_AIC_Selected",
    "SARIMA_Matched_90Day",
    "SARIMAX_Calendar_90Day",
    "SARIMAX_Historical_90Day"
]

available_reference_models = [
    name for name in reference_models
    if name in model_results.index
]

missing_reference_models = [
    name for name in reference_models
    if name not in model_results.index
]

assert "Weekly_Naive" in available_reference_models

xgb_reference_comparison_records = []

for name in xgb_operational_test_results.index:

    for reference in available_reference_models:

        reference_rmse = model_results.loc[reference, "RMSE"]
        xgb_rmse = xgb_test_results.loc[name, "RMSE"]

        xgb_reference_comparison_records.append({
            "XGBoost_Model": name,
            "Reference_Model": reference,
            "Reference_RMSE": reference_rmse,
            "XGBoost_RMSE": xgb_rmse,
            "RMSE_Reduction (%)":
                100 * (reference_rmse - xgb_rmse) / reference_rmse
        })

xgb_reference_comparison = pd.DataFrame(
    xgb_reference_comparison_records
)

print("\nVALIDATION-SELECTED XGBOOST VS REFERENCE MODELS")

display(
    xgb_reference_comparison.loc[
        xgb_reference_comparison["XGBoost_Model"]
        == best_operational_xgb
    ].round(4)
)

if missing_reference_models:

    print(
        "Reference models not present in consolidated results:",
        missing_reference_models
    )

# 11. Evaluate accuracy by forecast horizon

xgb_horizon_results = (
    xgb_hourly_test_results.groupby(
        ["Model", "Operational", "Horizon"],
        as_index=False
    ).agg(
        Observations=("Actual", "size"),
        MAE=("Absolute_Error", "mean"),
        MSE=("Squared_Error", "mean"),
        Mean_Error=("Error", "mean")
    )
)

xgb_horizon_results["RMSE"] = np.sqrt(
    xgb_horizon_results["MSE"]
)

assert len(xgb_horizon_results) == (
    number_of_models * FORECAST_HORIZON
)

assert xgb_horizon_results["Observations"].eq(
    forecast_origins
).all()

print("\nSELECTED XGBOOST ACCURACY BY FORECAST HORIZON")

display(
    xgb_horizon_results.loc[
        xgb_horizon_results["Model"] == best_operational_xgb
    ].round(4)
)

# 12. Plot rolling test forecasts

model_labels = {
    "XGBoost_Calendar": "Calendar",
    "XGBoost_Lags": "Calendar + Lags",
    "XGBoost_Rolling": "Calendar + Lags + Rolling",
    "XGBoost_Historical_Measured": "All Operational Features",
    "XGBoost_Conditional_Measured":
        "Conditional Measurements (Conditional only)"
}

fig, axes = plt.subplots(
    number_of_models, 1,
    figsize=(17, 15),
    sharex=True
)

for ax, name in zip(axes, xgb_specifications.keys()):

    ax.plot(
        y_xgb_test.index,
        y_xgb_test,
        color="black",
        linewidth=1,
        label="Actual"
    )

    ax.plot(
        xgb_test_predictions[name].index,
        xgb_test_predictions[name],
        color="steelblue",
        linewidth=1.2,
        label="24-hour forecast"
    )

    rmse = xgb_test_results.loc[name, "RMSE"]

    ax.set_title(
        f"{model_labels[name]} | RMSE: {rmse:.4f} kW"
    )

    ax.set_ylabel("Demand (kW)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")

axes[-1].set_xlabel("Date")

fig.suptitle(
    "XGBoost Rolling 24-Hour Test Forecasts",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig(
    FIGURE_DIR / "xgboost_test_forecasts.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 13. Plot operational model accuracy

plot_results = model_results["RMSE"].sort_values(
    ascending=False
)

fig, ax = plt.subplots(
    figsize=(13, max(6, len(plot_results) * 0.45))
)

colors = [
    "#4C78A8" if name.startswith("XGBoost") else "#9CA3AF"
    for name in plot_results.index
]

bars = ax.barh(
    plot_results.index,
    plot_results.values,
    color=colors
)

ax.bar_label(bars, fmt="%.4f", padding=4)
ax.set_xlim(0, plot_results.max() * 1.20)
ax.set_xlabel("RMSE (kW)")

ax.set_title(
    "Operational Test Forecast Accuracy\n"
    "Lower RMSE Indicates Better Performance",
    fontweight="bold"
)

ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_operational_test_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 14. Plot accuracy by forecast horizon

fig, ax = plt.subplots(figsize=(13, 6))

for name in xgb_operational_test_results.index:

    horizon_data = xgb_horizon_results.loc[
        xgb_horizon_results["Model"] == name
    ]

    ax.plot(
        horizon_data["Horizon"],
        horizon_data["RMSE"],
        marker="o",
        markersize=3,
        linewidth=1.5,
        label=model_labels[name]
    )

ax.set_xticks(range(1, FORECAST_HORIZON + 1))
ax.set_xlabel("Forecast Horizon (hours)")
ax.set_ylabel("RMSE (kW)")

ax.set_title(
    "Operational XGBoost Accuracy by Forecast Horizon",
    fontweight="bold"
)

ax.grid(alpha=0.2)
ax.legend()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_test_horizon_accuracy.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 15. Plot incremental feature contributions

operational_ablation = xgb_test_ablation.loc[
    xgb_test_ablation["Operational_Comparison"]
]

fig, ax = plt.subplots(figsize=(11, 5))

reductions = operational_ablation["RMSE_Reduction (%)"]

bars = ax.barh(
    operational_ablation["Added_Feature_Group"],
    reductions,
    color=[
        "#54A24B" if value > 0 else "#E45756"
        for value in reductions
    ]
)

ax.axvline(0, color="black", linewidth=1)
ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.margins(x=0.20)
ax.set_xlabel("RMSE Reduction (%)")

ax.set_title(
    "XGBoost Test Feature Ablation\n"
    "Positive Values Indicate Improved Accuracy",
    fontweight="bold"
)

ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_test_feature_ablation.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 16. Save all test outputs

xgb_test_results.to_csv(
    OUTPUT_DIR / "xgboost_test_results.csv"
)

xgb_test_forecasts.to_csv(
    OUTPUT_DIR / "xgboost_test_forecasts.csv"
)

xgb_daily_test_results.to_csv(
    OUTPUT_DIR / "xgboost_daily_test_results.csv",
    index=False
)

xgb_hourly_test_results.to_csv(
    OUTPUT_DIR / "xgboost_hourly_test_results.csv",
    index=False
)

xgb_test_availability.to_csv(
    OUTPUT_DIR / "xgboost_test_availability_checks.csv",
    index=False
)

xgb_test_ablation.to_csv(
    OUTPUT_DIR / "xgboost_test_ablation.csv",
    index=False
)

xgb_validation_test_comparison.to_csv(
    OUTPUT_DIR / "xgboost_validation_test_comparison.csv"
)

xgb_reference_comparison.to_csv(
    OUTPUT_DIR / "xgboost_test_reference_comparison.csv",
    index=False
)

xgb_horizon_results.to_csv(
    OUTPUT_DIR / "xgboost_test_horizon_accuracy.csv",
    index=False
)

pd.to_pickle(
    xgb_test_predictions,
    OUTPUT_DIR / "xgboost_test_predictions.pkl"
)

# Update consolidated operational results.

forecast_results.to_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results.to_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

forecast_results.to_csv(
    OUTPUT_DIR / "all_model_forecasts.csv"
)

model_results.to_csv(
    OUTPUT_DIR / "model_comparison.csv"
)

# 17. Final verification

best_observed_test_xgb = xgb_operational_test_results.index[0]

print("\n" + "=" * 70)
print("FINAL XGBOOST TEST VERIFICATION")
print("=" * 70)

print("Models restored:", len(xgb_final_models))
print("Models retrained: 0")
print("Additional hyperparameter searches: 0")

print("Operational models:", len(xgb_operational_test_results))
print("Conditional models:", len(xgb_conditional_test_results))
print("Test observations per model:", len(xgb_test))
print("Forecast origins per model:", forecast_origins)

print(
    "Total model-specific forecast origins:",
    len(xgb_daily_test_results)
)

print(
    "Operational forecast origins:",
    int(xgb_test_availability["Operational"].sum())
)

print(
    "Conditional forecast origins:",
    int((~xgb_test_availability["Operational"]).sum())
)

print("Total test forecasts:", len(xgb_hourly_test_results))

print(
    "Missing test forecasts:",
    xgb_test_forecasts.isna().sum().sum()
)

print(
    "Negative test forecasts:",
    xgb_test_results["Negative_Forecasts"].sum()
)

print(
    "Independent feature reconstruction checks:",
    len(verified_origins)
)

print(
    "Operational availability checks passed:",
    int(
        xgb_test_availability[
            "Operational_Availability_Passed"
        ].sum()
    )
)

print(
    "Existing forecasts matched:",
    "Yes" if previous_forecasts_verified else "Not available"
)

print("Forecast alignment verified: Yes")
print("Test observations used for fitting: 0")
print("Hyperparameters changed: No")
print("Conditional model excluded from operational ranking: Yes")

print(
    "Validation-selected operational XGBoost:",
    best_operational_xgb
)

print(
    "Validation-selected model test RMSE:",
    round(xgb_test_results.loc[best_operational_xgb, "RMSE"], 4)
)

print(
    "Lowest observed operational XGBoost test RMSE model:",
    best_observed_test_xgb
)

print(
    "Lowest observed operational XGBoost test RMSE:",
    round(xgb_test_results.loc[best_observed_test_xgb, "RMSE"], 4)
)

print("Model selection remains based on validation: Yes")
print("Consolidated operational models:", len(model_results))
print("Consolidated operational results updated: Yes")
print("Test tables and figures saved: Yes")

print(
    f"Total execution time: "
    f"{time.time() - step62_start:.2f} seconds"
)

print("\nSTEP 62.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 203 (zero-based) =====
# ============================================================
# STEP 63.2 - XGBOOST FORECAST ERROR DIAGNOSTICS
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from IPython.display import display

step63_start = time.time()

# Use the centrally configured project directories
assert DATA_DIR.is_dir()
assert OUTPUT_DIR.is_dir()

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("XGBOOST FORECAST ERROR DIAGNOSTICS")
print("=" * 70)

# ------------------------------------------------------------
# 1. Restore saved datasets and forecasts
# ------------------------------------------------------------

train_clean = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

forecast_results = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

selected_xgb_model = "XGBoost_Rolling"

diagnostic_models = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "XGBoost_Calendar",
    "XGBoost_Lags",
    "XGBoost_Rolling",
    "XGBoost_Historical_Measured"
]

required_columns = ["Actual"] + diagnostic_models

missing_columns = [
    col for col in required_columns
    if col not in forecast_results.columns
]

assert not missing_columns, (
    f"Missing forecast columns: {missing_columns}"
)

diagnostic_forecasts = (
    forecast_results[required_columns]
    .copy()
    .sort_index()
)

actual = diagnostic_forecasts["Actual"]

assert len(actual) == 336
assert actual.index.is_unique
assert actual.index.is_monotonic_increasing
assert diagnostic_forecasts.notna().all().all()
assert np.isfinite(
    diagnostic_forecasts.to_numpy()
).all()

assert train_clean.index.max() < actual.index.min()

assert actual.index.equals(
    pd.date_range(
        start=actual.index.min(),
        periods=336,
        freq="h"
    )
)

print(f"Selected XGBoost model: {selected_xgb_model}")
print(f"Test observations: {len(actual)}")
print(f"Models examined: {len(diagnostic_models)}")

# ------------------------------------------------------------
# 2. Forecast errors
# Positive error = underprediction
# ------------------------------------------------------------

forecast_errors = pd.DataFrame(
    index=actual.index
)

error_records = []
ljung_box_records = []

for name in diagnostic_models:

    prediction = diagnostic_forecasts[name]
    error = actual - prediction

    forecast_errors[name] = error

    jb = stats.jarque_bera(error)

    error_records.append({
        "Model": name,
        "Mean_Error": error.mean(),
        "Median_Error": error.median(),
        "Error_Std": error.std(ddof=1),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Maximum_Absolute_Error": error.abs().max(),
        "Skewness": stats.skew(error, bias=False),
        "Excess_Kurtosis": stats.kurtosis(
            error, fisher=True, bias=False
        ),
        "Jarque_Bera": jb.statistic,
        "JB_p_value": jb.pvalue,
        "Underprediction (%)": 100 * (error > 0).mean(),
        "Overprediction (%)": 100 * (error < 0).mean()
    })

    lb = acorr_ljungbox(
        error,
        lags=[12, 24, 48],
        return_df=True
    )

    for lag, row in lb.iterrows():

        ljung_box_records.append({
            "Model": name,
            "Lag": lag,
            "LB_Statistic": row["lb_stat"],
            "p_value": row["lb_pvalue"],
            "Reject_White_Noise_5pct":
                row["lb_pvalue"] < 0.05
        })

xgb_error_summary = (
    pd.DataFrame(error_records)
    .set_index("Model")
    .sort_values("RMSE")
)

xgb_error_ljung_box = pd.DataFrame(
    ljung_box_records
)

print("\nFORECAST ERROR SUMMARY")
display(xgb_error_summary.round(4))

print("\nLJUNG-BOX TEST: SELECTED XGBOOST")
display(
    xgb_error_ljung_box.loc[
        xgb_error_ljung_box["Model"]
        == selected_xgb_model
    ].round(6)
)

# ------------------------------------------------------------
# 3. Peak-demand performance
# Training-only 90th percentile threshold
# ------------------------------------------------------------

peak_threshold = float(
    train_clean.quantile(0.90)
)

peak_mask = actual >= peak_threshold
nonpeak_mask = ~peak_mask

assert peak_mask.sum() > 0
assert nonpeak_mask.sum() > 0

peak_records = []

for name in diagnostic_models:

    prediction = diagnostic_forecasts[name]

    for period, mask in [
        ("Peak", peak_mask),
        ("Non-peak", nonpeak_mask)
    ]:

        observed = actual.loc[mask]
        predicted = prediction.loc[mask]
        error = observed - predicted

        peak_records.append({
            "Model": name,
            "Demand_Period": period,
            "Observations": len(observed),
            "Mean_Actual": observed.mean(),
            "Mean_Forecast": predicted.mean(),
            "Mean_Error": error.mean(),
            "MAE": error.abs().mean(),
            "RMSE": np.sqrt(np.mean(error ** 2)),
            "Mean_Underestimation (%)":
                100 * error.mean() / observed.mean()
        })

xgb_peak_results = pd.DataFrame(peak_records)

print("\nPEAK-DEMAND ANALYSIS")
print(f"Training peak threshold: {peak_threshold:.4f} kW")
print(f"Peak test observations: {peak_mask.sum()}")
print(f"Non-peak observations: {nonpeak_mask.sum()}")

display(
    xgb_peak_results.loc[
        xgb_peak_results["Demand_Period"] == "Peak"
    ].sort_values("RMSE").round(4)
)

# ------------------------------------------------------------
# 4. Daily forecast performance
# ------------------------------------------------------------

daily_records = []

for name in diagnostic_models:

    error = forecast_errors[name]

    for date, group in error.groupby(
        error.index.normalize()
    ):

        assert len(group) == 24

        daily_records.append({
            "Date": date,
            "Model": name,
            "Observations": len(group),
            "MAE": group.abs().mean(),
            "RMSE": np.sqrt(np.mean(group ** 2)),
            "Mean_Error": group.mean()
        })

xgb_daily_diagnostics = pd.DataFrame(
    daily_records
)

daily_rmse = xgb_daily_diagnostics.pivot(
    index="Date",
    columns="Model",
    values="RMSE"
)

daily_winners = (
    daily_rmse.idxmin(axis=1)
    .value_counts()
    .reindex(diagnostic_models, fill_value=0)
    .rename("Days_With_Lowest_RMSE")
    .to_frame()
    .sort_values(
        "Days_With_Lowest_RMSE",
        ascending=False
    )
)

print("\nDAILY MODEL PERFORMANCE")
display(daily_rmse.round(4))

print("\nDAILY MODEL WINNERS")
display(daily_winners)

# ------------------------------------------------------------
# 5. Selected model: six diagnostic plots
# ------------------------------------------------------------

selected_prediction = diagnostic_forecasts[
    selected_xgb_model
]

selected_error = forecast_errors[
    selected_xgb_model
]

fig, axes = plt.subplots(
    3, 2,
    figsize=(17, 15)
)

# A. Forecast errors over time
axes[0, 0].plot(
    selected_error.index,
    selected_error,
    color="steelblue",
    linewidth=1
)

axes[0, 0].axhline(
    0, color="black", linestyle="--"
)

axes[0, 0].set_title("Forecast Errors Over Time")
axes[0, 0].set_ylabel("Actual − Forecast (kW)")
axes[0, 0].tick_params(axis="x", rotation=30)

# B. Error distribution
axes[0, 1].hist(
    selected_error,
    bins=30,
    color="steelblue",
    edgecolor="white",
    density=True
)

axes[0, 1].axvline(
    0, color="black", linestyle="--"
)

axes[0, 1].axvline(
    selected_error.mean(),
    color="darkred",
    linestyle="--",
    label="Mean error"
)

axes[0, 1].set_title("Forecast Error Distribution")
axes[0, 1].set_xlabel("Error (kW)")
axes[0, 1].legend()

# C. Error autocorrelation
plot_acf(
    selected_error,
    lags=72,
    zero=False,
    ax=axes[1, 0],
    alpha=0.05
)

axes[1, 0].set_title("Forecast Error Autocorrelation")
axes[1, 0].set_xlabel("Lag (hours)")

# D. Normal Q-Q plot
stats.probplot(
    selected_error,
    dist="norm",
    plot=axes[1, 1]
)

axes[1, 1].set_title("Normal Q-Q Plot")

# E. Actual versus predicted demand
axes[2, 0].scatter(
    actual.loc[nonpeak_mask],
    selected_prediction.loc[nonpeak_mask],
    alpha=0.55,
    color="steelblue",
    label="Non-peak"
)

axes[2, 0].scatter(
    actual.loc[peak_mask],
    selected_prediction.loc[peak_mask],
    alpha=0.75,
    color="darkorange",
    label="Peak"
)

upper_limit = max(
    actual.max(),
    selected_prediction.max()
)

axes[2, 0].plot(
    [0, upper_limit],
    [0, upper_limit],
    color="black",
    linestyle="--",
    label="Perfect forecast"
)

axes[2, 0].set_xlabel("Actual demand (kW)")
axes[2, 0].set_ylabel("Forecast demand (kW)")
axes[2, 0].set_title("Actual versus Forecast Demand")
axes[2, 0].legend()

# F. Error by hour of day
hourly_errors = [
    selected_error.loc[
        selected_error.index.hour == hour
    ].to_numpy()
    for hour in range(24)
]

axes[2, 1].boxplot(
    hourly_errors,
    positions=np.arange(24),
    showfliers=True
)

axes[2, 1].axhline(
    0, color="darkred", linestyle="--"
)

axes[2, 1].set_title("Forecast Errors by Hour of Day")
axes[2, 1].set_xlabel("Hour")
axes[2, 1].set_ylabel("Error (kW)")
axes[2, 1].set_xticks(range(0, 24, 2))

for ax in axes.flat:
    ax.grid(alpha=0.2)

fig.suptitle(
    "Validation-Selected XGBoost: Test Error Diagnostics",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

fig.savefig(
    FIGURE_DIR / "xgboost_test_error_diagnostics.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 6. Peak versus non-peak RMSE comparison
# ------------------------------------------------------------

peak_comparison = xgb_peak_results.pivot(
    index="Model",
    columns="Demand_Period",
    values="RMSE"
).loc[diagnostic_models]

ax = peak_comparison[
    ["Non-peak", "Peak"]
].plot(
    kind="bar",
    figsize=(14, 6),
    color=["steelblue", "darkorange"],
    width=0.75
)

ax.set_title(
    "Operational Models: Peak and Non-Peak Forecast Accuracy",
    fontweight="bold"
)

ax.set_ylabel("RMSE (kW)")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=30)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_peak_demand_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 7. Daily RMSE comparison
# ------------------------------------------------------------

comparison_models = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    selected_xgb_model
]

ax = daily_rmse[comparison_models].plot(
    figsize=(15, 6),
    marker="o",
    linewidth=1.8
)

ax.set_title(
    "Daily RMSE: XGBoost versus Reference Models",
    fontweight="bold"
)

ax.set_ylabel("RMSE (kW)")
ax.set_xlabel("Test date")
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "xgboost_daily_rmse_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ------------------------------------------------------------
# 8. Largest forecast errors
# ------------------------------------------------------------

largest_errors = pd.DataFrame({
    "Actual": actual,
    "Forecast": selected_prediction,
    "Error": selected_error,
    "Absolute_Error": selected_error.abs()
}).sort_values(
    "Absolute_Error",
    ascending=False
).head(10)

print("\nTEN LARGEST SELECTED XGBOOST ERRORS")
display(largest_errors.round(4))

# ------------------------------------------------------------
# 9. Save diagnostic results
# ------------------------------------------------------------

xgb_error_summary.to_csv(
    OUTPUT_DIR / "xgboost_test_error_summary.csv"
)

forecast_errors.to_csv(
    OUTPUT_DIR / "xgboost_test_forecast_errors.csv"
)

xgb_error_ljung_box.to_csv(
    OUTPUT_DIR / "xgboost_test_error_ljung_box.csv",
    index=False
)

xgb_peak_results.to_csv(
    OUTPUT_DIR / "xgboost_peak_demand_results.csv",
    index=False
)

xgb_daily_diagnostics.to_csv(
    OUTPUT_DIR / "xgboost_daily_error_diagnostics.csv",
    index=False
)

daily_winners.to_csv(
    OUTPUT_DIR / "xgboost_daily_model_winners.csv"
)

largest_errors.to_csv(
    OUTPUT_DIR / "xgboost_largest_test_errors.csv"
)

# ------------------------------------------------------------
# 10. Final verification
# ------------------------------------------------------------

assert forecast_errors.shape == (336, 7)
assert forecast_errors.notna().all().all()
assert len(xgb_daily_diagnostics) == 14 * 7
assert len(xgb_peak_results) == 2 * 7
assert len(xgb_error_ljung_box) == 3 * 7

assert np.isclose(
    xgb_error_summary.loc[
        selected_xgb_model, "RMSE"
    ],
    0.6735,
    atol=0.0001
)

print("\n" + "=" * 70)
print("FINAL ERROR DIAGNOSTICS VERIFICATION")
print("=" * 70)

print(f"Selected model: {selected_xgb_model}")
print(f"Models examined: {len(diagnostic_models)}")
print(f"Observations per model: {len(actual)}")
print(f"Total errors analysed: {forecast_errors.size}")
print(f"Peak observations: {peak_mask.sum()}")
print(f"Daily comparisons: {len(daily_rmse)}")

print(
    f"Selected model mean error: "
    f"{selected_error.mean():.4f} kW"
)

print(
    f"Selected model RMSE: "
    f"{np.sqrt(np.mean(selected_error ** 2)):.4f} kW"
)

print("Missing errors: 0")
print("Models retrained: 0")
print("Hyperparameters changed: No")
print("Model selection changed: No")
print("Conditional model included: No")
print("Diagnostic tables saved: 7")
print("Diagnostic figures saved: 3")

print(
    f"Total execution time: "
    f"{time.time() - step63_start:.2f} seconds"
)

print("\nSTEP 63.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 206 (zero-based) =====
# Step 64.2 – Runtime readiness check

import pandas as pd
from pathlib import Path

print("=" * 70)
print("XGBOOST FUTURE FORECAST – READINESS CHECK")
print("=" * 70)

print("\nAvailable XGBoost objects:")

for name, obj in list(globals().items()):
    if not name.startswith("_") and "xgb" in name.lower():
        print(f"{name}: {type(obj).__name__}")

print("\nAvailable feature engineering functions:")

for name, obj in list(globals().items()):
    if not name.startswith("_") and callable(obj):
        if "feature" in name.lower() or "exog" in name.lower():
            print(name)

print("\nSaved XGBoost model files:")

for path in sorted(Path(MODEL_DIR).rglob("*")):
    if path.is_file() and "xgb" in path.name.lower():
        print(path.name)

print("\nHistorical data availability:")

for name in ["hourly", "train_clean", "test",
             "measured_train_clean", "measured_test"]:
    if name in globals():
        obj = globals()[name]
        print(f"{name}: {obj.shape}")
        print(f"Latest timestamp: {obj.index.max()}")
    else:
        print(f"{name}: Not loaded")

print("\nREADINESS CHECK COMPLETED.")
print("=" * 70)

# ===== Notebook cell 207 (zero-based) =====
# Step 64.2 – XGBoost next-24-hour future forecasting

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

step64_start = time.time()

print("=" * 70)
print("XGBOOST NEXT-24-HOUR FUTURE FORECASTING")
print("=" * 70)

# 1. Reconstruct complete available historical data

target_column = "Global_active_power"

measured_variables = [
    "Global_reactive_power",
    "Voltage",
    "Global_intensity"
]

required_columns = [target_column] + measured_variables

additional_history = hourly.loc[
    hourly.index > measured_test.index.max(),
    required_columns
].copy()

xgb_complete_history = pd.concat([
    measured_train_clean[required_columns],
    measured_test[required_columns],
    additional_history
]).sort_index().asfreq("h")

assert len(xgb_complete_history) == 34587
assert xgb_complete_history.index.is_unique
assert xgb_complete_history.index.is_monotonic_increasing
assert not xgb_complete_history.isna().any().any()

latest_xgb_timestamp = xgb_complete_history.index.max()

xgb_future_index = pd.date_range(
    start=latest_xgb_timestamp + pd.Timedelta(hours=1),
    periods=24,
    freq="h"
)

print("\nHISTORICAL DATA")

print("Historical observations:", len(xgb_complete_history))
print("Additional observations:", len(additional_history))
print("Forecast origin:", latest_xgb_timestamp)
print("Forecast start:", xgb_future_index.min())
print("Forecast end:", xgb_future_index.max())

# 2. Append unknown future observations

xgb_future_placeholder = pd.DataFrame(
    np.nan,
    index=xgb_future_index,
    columns=required_columns
)

xgb_extended_history = pd.concat([
    xgb_complete_history,
    xgb_future_placeholder
])

assert xgb_extended_history.loc[
    xgb_future_index, required_columns
].isna().all().all()

# 3. Reuse the original feature engineering function
# Correctly unpack both returned objects

xgb_extended_features, xgb_future_feature_groups = (
    create_xgboost_features(xgb_extended_history)
)

assert isinstance(xgb_extended_features, pd.DataFrame)
assert isinstance(xgb_future_feature_groups, dict)
assert xgb_extended_features.shape == (34611, 51)

xgb_future_features = xgb_extended_features.loc[
    xgb_future_index
].copy()

assert xgb_future_features.shape == (24, 51)

# 4. Verify feature availability and prevent leakage

future_operational_columns = (
    xgb_future_feature_groups["Calendar"]
    + xgb_future_feature_groups["Demand_Lags"]
    + xgb_future_feature_groups["Demand_Rolling"]
    + xgb_future_feature_groups["Historical_Measured"]
)

future_conditional_columns = (
    xgb_future_feature_groups["Conditional_Measured"]
)

assert len(future_operational_columns) == 48
assert len(future_conditional_columns) == 3

assert np.isfinite(
    xgb_future_features[
        future_operational_columns
    ].to_numpy(dtype=float)
).all()

assert xgb_future_features[
    future_conditional_columns
].isna().all().all()

# Verify the latest possible source timestamp

latest_lag_source = (
    xgb_future_index.max() - pd.Timedelta(hours=24)
)

latest_rolling_source = (
    xgb_future_index.max() - pd.Timedelta(hours=24)
)

assert latest_lag_source <= latest_xgb_timestamp
assert latest_rolling_source <= latest_xgb_timestamp

# Verify demand lag construction directly

for lag in [24, 48, 72, 96, 120, 144, 168]:

    source_index = (
        xgb_future_index - pd.Timedelta(hours=lag)
    )

    assert source_index.max() <= latest_xgb_timestamp

    expected_values = xgb_complete_history.loc[
        source_index, target_column
    ].to_numpy()

    np.testing.assert_allclose(
        xgb_future_features[
            f"Demand_Lag_{lag}"
        ].to_numpy(),
        expected_values
    )

print("\nFEATURE AVAILABILITY VERIFICATION")

print("Total engineered features:", 51)
print("Available operational features:", 48)
print("Unavailable conditional features:", 3)
print("Latest lag source:", latest_lag_source)
print("Latest rolling source:", latest_rolling_source)
print("Future information leakage: No")

# 5. Verify consistency with previous feature engineering

historical_check_index = xgb_features.index.intersection(
    xgb_extended_features.index
)

historical_check_index = historical_check_index[
    historical_check_index <= measured_test.index.max()
][-336:]

assert len(historical_check_index) == 336

np.testing.assert_allclose(
    xgb_extended_features.loc[
        historical_check_index,
        future_operational_columns
    ].to_numpy(dtype=float),

    xgb_features.loc[
        historical_check_index,
        future_operational_columns
    ].to_numpy(dtype=float),

    rtol=1e-6,
    atol=1e-8,
    equal_nan=True
)

print("Historical feature consistency: Passed")

# 6. Generate forecasts using existing fitted models

xgb_future_models = [
    "XGBoost_Calendar",
    "XGBoost_Lags",
    "XGBoost_Rolling",
    "XGBoost_Historical_Measured"
]

assert best_operational_xgb == "XGBoost_Rolling"

expected_feature_counts = {
    "XGBoost_Calendar": 11,
    "XGBoost_Lags": 18,
    "XGBoost_Rolling": 30,
    "XGBoost_Historical_Measured": 48
}

xgb_future_forecasts = pd.DataFrame(
    index=xgb_future_index
)

xgb_future_forecasts.index.name = "Datetime"

xgb_future_summary_records = []

for model_name in xgb_future_models:

    fitted_model = xgb_final_models[model_name]

    model_columns = list(
        fitted_model.get_booster().feature_names
    )

    assert model_columns == list(
        xgb_specifications[model_name]
    )

    assert len(model_columns) == (
        expected_feature_counts[model_name]
    )

    assert set(model_columns).issubset(
        future_operational_columns
    )

    assert not set(model_columns).intersection(
        future_conditional_columns
    )

    X_future = xgb_future_features[
        model_columns
    ].copy()

    assert len(X_future) == 24

    assert np.isfinite(
        X_future.to_numpy(dtype=float)
    ).all()

    future_predictions = fitted_model.predict(
        X_future
    )

    assert len(future_predictions) == 24
    assert np.isfinite(future_predictions).all()

    forecast_series = pd.Series(
        future_predictions,
        index=xgb_future_index
    )

    xgb_future_forecasts[model_name] = forecast_series

    xgb_future_summary_records.append({
        "Model": model_name,
        "Validation_Selected": (
            model_name == best_operational_xgb
        ),
        "Features": len(model_columns),
        "Forecast_Hours": len(forecast_series),
        "Mean_Demand_kW": forecast_series.mean(),
        "Minimum_Demand_kW": forecast_series.min(),
        "Minimum_Time": forecast_series.idxmin(),
        "Peak_Demand_kW": forecast_series.max(),
        "Peak_Time": forecast_series.idxmax(),
        "Total_Energy_kWh": forecast_series.sum(),
        "Negative_Forecasts": int(
            (forecast_series < 0).sum()
        )
    })

    print(
        f"{model_name}: "
        f"24 forecasts generated using "
        f"{len(model_columns)} features"
    )

xgb_future_summary = pd.DataFrame(
    xgb_future_summary_records
).set_index("Model")

selected_xgb_future_forecast = (
    xgb_future_forecasts[best_operational_xgb].copy()
)

print("\nFUTURE FORECAST SUMMARY")
display(xgb_future_summary.round(4))

print("\nNEXT 24 HOURS – FORECAST VALUES")
display(xgb_future_forecasts.round(4))

# 7. Visualise all operational future forecasts

model_labels = {
    "XGBoost_Calendar": "Calendar",
    "XGBoost_Lags": "Calendar + Lags",
    "XGBoost_Rolling": "Calendar + Lags + Rolling",
    "XGBoost_Historical_Measured": "All Operational Features"
}

recent_xgb_history = xgb_complete_history[
    target_column
].iloc[-72:]

fig, ax = plt.subplots(figsize=(16, 6))

ax.plot(
    recent_xgb_history.index,
    recent_xgb_history.values,
    color="black",
    linewidth=1.8,
    label="Observed electricity demand"
)

for model_name in xgb_future_models:

    is_selected = model_name == best_operational_xgb

    ax.plot(
        xgb_future_index,
        xgb_future_forecasts[model_name],
        linewidth=2.5 if is_selected else 1.4,
        linestyle="-" if is_selected else "--",
        alpha=1.0 if is_selected else 0.75,
        label=model_labels[model_name] + (
            " (Selected)" if is_selected else ""
        )
    )

ax.axvline(
    latest_xgb_timestamp,
    color="darkred",
    linestyle="--",
    linewidth=1.5,
    label="Forecast origin"
)

ax.axvspan(
    latest_xgb_timestamp,
    xgb_future_index.max(),
    color="grey",
    alpha=0.08
)

ax.set_title(
    "XGBoost Next-24-Hour Electricity Demand Forecasts",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Date and time")
ax.set_ylabel("Electricity demand (kW)")
ax.grid(alpha=0.25)
ax.legend(loc="upper left")

fig.autofmt_xdate()
plt.tight_layout()

fig.savefig(
    FIGURE_DIR / "xgboost_next_24_hours.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 8. Selected model hourly demand profile

fig, ax = plt.subplots(figsize=(14, 5))

ax.bar(
    xgb_future_index.strftime("%H:%M"),
    selected_xgb_future_forecast.values,
    color="steelblue",
    edgecolor="white"
)

peak_position = int(
    np.argmax(selected_xgb_future_forecast.values)
)

ax.patches[peak_position].set_facecolor("darkorange")

ax.set_title(
    "Validation-Selected XGBoost: Next-24-Hour Demand Profile",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Forecast hour")
ax.set_ylabel("Predicted demand (kW)")
ax.tick_params(axis="x", rotation=45)
ax.grid(axis="y", alpha=0.25)

ax.text(
    peak_position,
    selected_xgb_future_forecast.max(),
    f"{selected_xgb_future_forecast.max():.2f} kW",
    ha="center",
    va="bottom",
    fontweight="bold"
)

ax.set_ylim(
    0,
    max(selected_xgb_future_forecast.max() * 1.15, 0.1)
)

plt.tight_layout()

fig.savefig(
    FIGURE_DIR / "xgboost_selected_future_profile.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 9. Final verification

assert xgb_future_forecasts.shape == (24, 4)

assert xgb_future_forecasts.index.equals(
    xgb_future_index
)

assert not xgb_future_forecasts.isna().any().any()

assert np.isfinite(
    xgb_future_forecasts.to_numpy()
).all()

assert (
    xgb_future_forecasts.index.min()
    > latest_xgb_timestamp
)

assert "XGBoost_Conditional_Measured" not in (
    xgb_future_forecasts.columns
)

negative_forecasts = int(
    (xgb_future_forecasts < 0).sum().sum()
)

# 10. Save future forecasts

xgb_future_forecasts.to_csv(
    OUTPUT_DIR / "xgboost_next_24_hours.csv"
)

xgb_future_summary.to_csv(
    OUTPUT_DIR / "xgboost_future_summary.csv"
)

xgb_future_forecasts.to_pickle(
    OUTPUT_DIR / "xgboost_future_forecasts.pkl"
)

selected_xgb_future_forecast.to_pickle(
    OUTPUT_DIR / "xgboost_selected_future_forecast.pkl"
)

# 11. Completion summary

print("\n" + "=" * 70)
print("FINAL FUTURE FORECAST VERIFICATION")
print("=" * 70)

print("Historical observations:", len(xgb_complete_history))
print("Forecast origin:", latest_xgb_timestamp)
print("Forecast start:", xgb_future_index.min())
print("Forecast end:", xgb_future_index.max())
print("Operational models:", len(xgb_future_models))
print("Selected model:", best_operational_xgb)
print("Selected model features:", 30)
print("Forecast hours per model:", len(xgb_future_index))
print("Total forecast values:", xgb_future_forecasts.size)

print(
    "Missing forecasts:",
    xgb_future_forecasts.isna().sum().sum()
)

print("Negative forecasts:", negative_forecasts)
print("Historical feature consistency: Passed")
print("Forecast index alignment: Passed")
print("Feature availability verification: Passed")
print("Future measured observations supplied: No")
print("Conditional model excluded: Yes")
print("Models retrained: 0")
print("Model selection changed: No")
print("Forecast files saved: 4")
print("Figures saved: 2")

print("\nSELECTED XGBOOST FUTURE FORECAST")

print(
    f"Mean demand: "
    f"{selected_xgb_future_forecast.mean():.4f} kW"
)

print(
    f"Minimum demand: "
    f"{selected_xgb_future_forecast.min():.4f} kW"
)

print(
    f"Minimum time: "
    f"{selected_xgb_future_forecast.idxmin()}"
)

print(
    f"Peak demand: "
    f"{selected_xgb_future_forecast.max():.4f} kW"
)

print(
    f"Peak time: "
    f"{selected_xgb_future_forecast.idxmax()}"
)

print(
    f"Estimated total energy: "
    f"{selected_xgb_future_forecast.sum():.4f} kWh"
)

print(
    f"\nTotal execution time: "
    f"{time.time() - step64_start:.2f} seconds"
)

print("\nSTEP 64.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 209 (zero-based) =====
# Step 65.2 – Chronos environment and compatibility check

import sys
import platform
import shutil
import importlib.metadata as metadata
import psutil
import torch
import pandas as pd
import numpy as np

print("=" * 70)
print("CHRONOS ENVIRONMENT AND COMPATIBILITY CHECK")
print("=" * 70)

# 1. Python and operating system

print("\nSYSTEM INFORMATION")
print("Python version:", sys.version.split()[0])
print("Operating system:", platform.system())
print("CPU cores:", psutil.cpu_count())

# 2. Existing package versions

print("\nPACKAGE VERSIONS")

packages = [
    "torch",
    "transformers",
    "accelerate",
    "chronos-forecasting",
    "huggingface-hub",
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "statsmodels"
]

for package in packages:
    try:
        print(f"{package}: {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        print(f"{package}: Not installed")

# 3. Hardware availability

print("\nHARDWARE AVAILABILITY")

cuda_available = torch.cuda.is_available()

chronos_device = "cuda" if cuda_available else "cpu"

print("CUDA available:", cuda_available)
print("Selected device:", chronos_device)

if cuda_available:
    gpu_properties = torch.cuda.get_device_properties(0)

    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
    print(
        "GPU memory:",
        round(gpu_properties.total_memory / 1024**3, 2),
        "GB"
    )

# 4. RAM and storage availability

memory = psutil.virtual_memory()
disk = shutil.disk_usage("/content")

print("\nMEMORY AND STORAGE")

print("Total RAM:", round(memory.total / 1024**3, 2), "GB")
print("Available RAM:", round(memory.available / 1024**3, 2), "GB")
print("RAM usage:", memory.percent, "%")
print("Available disk space:", round(disk.free / 1024**3, 2), "GB")

# 5. Verify saved forecasting datasets

print("\nDATASET VERIFICATION")

chronos_train = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

chronos_test = pd.read_pickle(
    DATA_DIR / "test_dataset.pkl"
)

assert isinstance(chronos_train, pd.Series)
assert isinstance(chronos_test, pd.Series)

assert len(chronos_train) == 34230
assert len(chronos_test) == 336

assert chronos_train.notna().all()
assert chronos_test.notna().all()

assert chronos_train.index.is_unique
assert chronos_test.index.is_unique

assert chronos_train.index.max() < chronos_test.index.min()

assert (
    chronos_train.index.max() + pd.Timedelta(hours=1)
    == chronos_test.index.min()
)

print("Training observations:", len(chronos_train))
print("Test observations:", len(chronos_test))
print("Training start:", chronos_train.index.min())
print("Training end:", chronos_train.index.max())
print("Test start:", chronos_test.index.min())
print("Test end:", chronos_test.index.max())

# 6. Establish consistent forecasting settings

CHRONOS_FORECAST_HORIZON = 24
CHRONOS_VALIDATION_HOURS = 336

chronos_development = chronos_train.iloc[
    :-CHRONOS_VALIDATION_HOURS
].copy()

chronos_validation = chronos_train.iloc[
    -CHRONOS_VALIDATION_HOURS:
].copy()

assert len(chronos_development) == 33894
assert len(chronos_validation) == 336

assert len(chronos_test) % CHRONOS_FORECAST_HORIZON == 0

print("\nFORECASTING CONFIGURATION")

print("Development observations:", len(chronos_development))
print("Validation observations:", len(chronos_validation))
print("Validation start:", chronos_validation.index.min())
print("Validation end:", chronos_validation.index.max())
print("Forecast horizon:", CHRONOS_FORECAST_HORIZON)
print("Validation forecast origins:", len(chronos_validation) // 24)
print("Test forecast origins:", len(chronos_test) // 24)

# 7. Verify previous model results

chronos_reference_forecasts = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

assert chronos_reference_forecasts.index.equals(
    chronos_test.index
)

np.testing.assert_allclose(
    chronos_reference_forecasts["Actual"].to_numpy(),
    chronos_test.to_numpy()
)

print("\nREFERENCE MODELS AVAILABLE")

for column in chronos_reference_forecasts.columns:
    if column != "Actual":
        print(column)

# 8. Final readiness summary

print("\n" + "=" * 70)
print("CHRONOS READINESS SUMMARY")
print("=" * 70)

print("Computational device:", chronos_device)
print("Training and test datasets verified: Yes")
print("Missing target observations: 0")
print("Training-test overlap: No")
print("Reference forecast alignment: Passed")
print("Packages installed or upgraded: 0")
print("Existing models retrained: 0")
print("Foundation models downloaded: 0")
print("Test forecasts generated: 0")

print("\nSTEP 65.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 210 (zero-based) =====
# Step 65.3 – Chronos installation compatibility check

import sys
import subprocess
import gc
import psutil

print("=" * 70)
print("CHRONOS INSTALLATION COMPATIBILITY CHECK")
print("=" * 70)

# 1. Release unused Python objects

gc.collect()

print(
    "\nAvailable RAM:",
    round(psutil.virtual_memory().available / 1024**3, 2),
    "GB"
)

# 2. Check installation requirements without installing

command = [
    sys.executable,
    "-m",
    "pip",
    "install",
    "--dry-run",
    "--disable-pip-version-check",
    "chronos-forecasting"
]

print("\nChecking Chronos package dependencies...\n")

result = subprocess.run(
    command,
    capture_output=True,
    text=True
)

print(result.stdout)

if result.stderr:
    print("\nAdditional installation messages:")
    print(result.stderr)

# 3. Verify dependency resolution

print("\n" + "=" * 70)
print("INSTALLATION COMPATIBILITY SUMMARY")
print("=" * 70)

print("Return code:", result.returncode)

if result.returncode == 0:
    print("Dependency resolution: Successful")
    print("Chronos installation plan: Available")
else:
    print("Dependency resolution: Failed")
    print("Further compatibility checks required")

print("Packages installed: 0")
print("Existing packages modified: 0")
print("Existing models retrained: 0")
print("Runtime restarted: No")

print("\nCOMPATIBILITY CHECK COMPLETED.")
print("=" * 70)

# ===== Notebook cell 211 (zero-based) =====
# Step 65.4 – Chronos installation and pretrained model loading

import sys
import subprocess
import time
import gc
import psutil
import importlib.metadata as metadata
import numpy as np
import pandas as pd
import torch

step65_start = time.time()

print("=" * 70)
print("CHRONOS INSTALLATION AND PRETRAINED MODEL LOADING")
print("=" * 70)

# 1. Record existing package versions

protected_packages = [
    "torch",
    "transformers",
    "accelerate",
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "statsmodels"
]

package_versions_before = {
    package: metadata.version(package)
    for package in protected_packages
}

# 2. Install the verified Chronos version
# Prevent modifications to existing dependencies

print("\nINSTALLING CHRONOS")

installation_start = time.time()

subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-deps",
        "--disable-pip-version-check",
        "chronos-forecasting==3.0.0"
    ],
    check=True
)

chronos_installation_seconds = (
    time.time() - installation_start
)

chronos_package_version = metadata.version(
    "chronos-forecasting"
)

print("\nInstalled Chronos version:",
      chronos_package_version)

# 3. Verify existing packages remain unchanged

package_versions_after = {
    package: metadata.version(package)
    for package in protected_packages
}

assert package_versions_before == package_versions_after

print("Existing package versions unchanged: Yes")

# 4. Import Chronos

from chronos import BaseChronosPipeline

print("Chronos import: Successful")

# 5. Configure computational resources

gc.collect()

chronos_device = "cuda" if torch.cuda.is_available() else "cpu"

if chronos_device == "cpu":
    torch.set_num_threads(2)

chronos_model_id = "amazon/chronos-bolt-small"

print("\nMODEL CONFIGURATION")

print("Model checkpoint:", chronos_model_id)
print("Device:", chronos_device)
print("Numerical precision: float32")
print("Available RAM before loading:",
      round(psutil.virtual_memory().available / 1024**3, 2),
      "GB")

# 6. Download and load pretrained model

print("\nLOADING PRETRAINED MODEL")

model_loading_start = time.time()

chronos_pipeline = BaseChronosPipeline.from_pretrained(
    chronos_model_id,
    device_map=chronos_device,
    torch_dtype=torch.float32
)

chronos_loading_seconds = (
    time.time() - model_loading_start
)

chronos_pipeline.model.eval()

chronos_parameter_count = sum(
    parameter.numel()
    for parameter in chronos_pipeline.model.parameters()
)

print("Pipeline type:", type(chronos_pipeline).__name__)
print("Model parameters:", f"{chronos_parameter_count:,}")
print("Model loading time:",
      round(chronos_loading_seconds, 2),
      "seconds")


# ===== Notebook cell 212 (zero-based) =====
# Step 65.4 – Corrected Chronos inference and setup verification

import time
import inspect
import gc
import psutil
import numpy as np
import pandas as pd
import torch

recovery_start = time.time()

print("=" * 70)
print("CHRONOS CORRECTED INFERENCE AND SETUP VERIFICATION")
print("=" * 70)

# 1. Verify the existing pretrained model

assert chronos_pipeline is not None

assert chronos_model_id == "amazon/chronos-bolt-small"

chronos_pipeline.model.eval()

print("\nMODEL VERIFICATION")

print("Model checkpoint:", chronos_model_id)
print("Pipeline type:", type(chronos_pipeline).__name__)
print("Model parameters:", f"{chronos_parameter_count:,}")
print("Package version:", chronos_package_version)
print("Device:", chronos_device)

print("\nPrediction function signature:")

print(
    inspect.signature(
        chronos_pipeline.predict_quantiles
    )
)

# 2. Construct development-only inference context

chronos_smoke_context_length = 512

chronos_smoke_context = torch.tensor(
    chronos_development.iloc[
        -chronos_smoke_context_length:
    ].to_numpy(dtype=np.float32),
    dtype=torch.float32
)

chronos_quantile_levels = [0.1, 0.5, 0.9]

assert len(chronos_smoke_context) == 512
assert torch.isfinite(chronos_smoke_context).all()

assert (
    chronos_development.index.max()
    < chronos_validation.index.min()
)

print("\nDEVELOPMENT-ONLY INFERENCE CHECK")

print("Context observations:", len(chronos_smoke_context))
print("Context end:", chronos_development.index.max())
print("Forecast horizon:", 24)

# 3. Generate forecasts using the corrected API
# Pass the input tensor positionally for compatibility

inference_start = time.time()

with torch.inference_mode():

    chronos_smoke_quantiles, chronos_smoke_mean = (
        chronos_pipeline.predict_quantiles(
            chronos_smoke_context,
            prediction_length=24,
            quantile_levels=chronos_quantile_levels
        )
    )

chronos_smoke_seconds = (
    time.time() - inference_start
)

# 4. Convert predictions to NumPy arrays

chronos_smoke_quantiles_np = (
    chronos_smoke_quantiles.detach().cpu().numpy()
)

chronos_smoke_mean_np = (
    chronos_smoke_mean.detach().cpu().numpy()
)

print("\nFORECAST DIMENSIONS")

print(
    "Quantile forecast shape:",
    chronos_smoke_quantiles_np.shape
)

print(
    "Point forecast shape:",
    chronos_smoke_mean_np.shape
)

assert chronos_smoke_quantiles_np.shape == (1, 24, 3)
assert chronos_smoke_mean_np.shape == (1, 24)

assert np.isfinite(
    chronos_smoke_quantiles_np
).all()

assert np.isfinite(
    chronos_smoke_mean_np
).all()

# 5. Check quantile ordering

quantile_crossings = int(
    (
        np.diff(
            chronos_smoke_quantiles_np,
            axis=-1
        ) < 0
    ).sum()
)

chronos_smoke_index = pd.date_range(
    start=chronos_development.index.max()
    + pd.Timedelta(hours=1),
    periods=24,
    freq="h"
)

chronos_smoke_forecast = pd.DataFrame({
    "Horizon": np.arange(1, 25),
    "Lower_80_kW": chronos_smoke_quantiles_np[0, :, 0],
    "Median_kW": chronos_smoke_quantiles_np[0, :, 1],
    "Upper_80_kW": chronos_smoke_quantiles_np[0, :, 2],
    "Pipeline_Mean_kW": chronos_smoke_mean_np[0]
}, index=chronos_smoke_index)

chronos_smoke_forecast.index.name = "Datetime"

chronos_smoke_forecast["Interval_Width_kW"] = (
    chronos_smoke_forecast["Upper_80_kW"]
    - chronos_smoke_forecast["Lower_80_kW"]
)

print("\nDEVELOPMENT INFERENCE FORECASTS")

display(chronos_smoke_forecast.round(4))

print("\nINFERENCE SUMMARY")

print("Forecast observations:", len(chronos_smoke_forecast))

print(
    "Mean median forecast:",
    round(
        chronos_smoke_forecast["Median_kW"].mean(),
        4
    ),
    "kW"
)

print(
    "Mean interval width:",
    round(
        chronos_smoke_forecast["Interval_Width_kW"].mean(),
        4
    ),
    "kW"
)

print("Quantile crossings:", quantile_crossings)

print(
    "Negative median forecasts:",
    int(
        (chronos_smoke_forecast["Median_kW"] < 0).sum()
    )
)

print(
    "Inference time:",
    round(chronos_smoke_seconds, 4),
    "seconds"
)

# 6. Save reproducible model setup metadata

chronos_setup_metadata = {
    "Model_ID": chronos_model_id,
    "Package_Version": chronos_package_version,
    "Pipeline_Type": type(chronos_pipeline).__name__,
    "Parameters": chronos_parameter_count,
    "Device": chronos_device,
    "Precision": "float32",
    "Forecast_Horizon": 24,
    "Smoke_Test_Context_Length": 512,
    "Quantile_Levels": chronos_quantile_levels,
    "Nominal_Interval_Coverage": 0.80,
    "Installation_Seconds": chronos_installation_seconds,
    "Loading_Seconds": chronos_loading_seconds,
    "Smoke_Test_Inference_Seconds": chronos_smoke_seconds,
    "Smoke_Test_Quantile_Crossings": quantile_crossings,
    "Fine_Tuned": False,
    "Protected_Package_Versions": package_versions_after,
    "Prediction_API": str(
        inspect.signature(
            chronos_pipeline.predict_quantiles
        )
    )
}

pd.to_pickle(
    chronos_setup_metadata,
    MODEL_DIR / "chronos_setup_metadata.pkl"
)

chronos_smoke_forecast.to_csv(
    OUTPUT_DIR / "chronos_development_inference_check.csv"
)

# 7. Final verification

assert package_versions_before == package_versions_after
assert len(chronos_smoke_forecast) == 24
assert chronos_smoke_forecast.notna().all().all()

gc.collect()

print("\n" + "=" * 70)
print("FINAL CHRONOS SETUP VERIFICATION")
print("=" * 70)

print("Chronos installed: Yes")
print("Chronos version:", chronos_package_version)
print("Pretrained model loaded: Yes")
print("Model checkpoint:", chronos_model_id)
print("Model parameters:", f"{chronos_parameter_count:,}")
print("Computational device:", chronos_device)
print("Development inference check: Passed")
print("Forecast horizon: 24")
print("Missing forecast values: 0")
print("Quantile crossings:", quantile_crossings)
print("Existing package versions unchanged: Yes")
print("Dataset-specific fine-tuning: No")
print("Validation observations supplied as inputs: 0")
print("Test observations supplied as inputs: 0")
print("Test forecasts generated: 0")
print("Existing models retrained: 0")
print("Setup metadata saved: Yes")
print("Development inference results saved: Yes")

print(
    "Available RAM:",
    round(psutil.virtual_memory().available / 1024**3, 2),
    "GB"
)

print(
    "Recovery execution time:",
    round(time.time() - recovery_start, 2),
    "seconds"
)

print("\nSTEP 65.4 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 215 (zero-based) =====
# Step 66.2 – Chronos rolling-origin validation
# and context-length optimisation

import time
import gc
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

step66_start = time.time()

print("=" * 70)
print("CHRONOS VALIDATION AND CONTEXT-LENGTH OPTIMISATION")
print("=" * 70)

# 1. Establish validation configuration

chronos_context_lengths = [
    168, 336, 512, 672, 1024, 2048
]

CHRONOS_FORECAST_HORIZON = 24
CHRONOS_VALIDATION_HOURS = 336

chronos_quantile_levels = [0.1, 0.5, 0.9]

chronos_interval_alpha = 0.20

chronos_validation_origins = (
    len(chronos_validation)
    // CHRONOS_FORECAST_HORIZON
)

assert len(chronos_development) == 33894
assert len(chronos_validation) == 336
assert chronos_validation_origins == 14

assert chronos_development.notna().all()
assert chronos_validation.notna().all()

assert chronos_development.index.max() < (
    chronos_validation.index.min()
)

assert chronos_validation.index.max() < (
    chronos_test.index.min()
)

chronos_pipeline.model.eval()

print("\nVALIDATION CONFIGURATION")

print("Model:", chronos_model_id)
print("Device:", chronos_device)
print("Context lengths:", chronos_context_lengths)
print("Validation observations:", len(chronos_validation))
print("Forecast origins per configuration:",
      chronos_validation_origins)
print("Forecast horizon:", CHRONOS_FORECAST_HORIZON)
print("Selection criterion: Minimum validation RMSE")
print("Nominal prediction interval coverage: 80%")

# 2. Define reusable Chronos forecasting function

def generate_chronos_forecast(
    history,
    context_length,
    forecast_horizon=24
):

    assert len(history) >= context_length

    context_series = history.iloc[
        -context_length:
    ].copy()

    assert context_series.notna().all()

    context_tensor = torch.tensor(
        context_series.to_numpy(dtype=np.float32),
        dtype=torch.float32
    )

    assert torch.isfinite(context_tensor).all()

    inference_start = time.time()

    with torch.inference_mode():

        quantile_predictions, point_predictions = (
            chronos_pipeline.predict_quantiles(
                context_tensor,
                prediction_length=forecast_horizon,
                quantile_levels=chronos_quantile_levels
            )
        )

    inference_seconds = (
        time.time() - inference_start
    )

    quantiles = (
        quantile_predictions
        .detach()
        .cpu()
        .numpy()
    )

    assert quantiles.shape == (
        1, forecast_horizon, 3
    )

    assert np.isfinite(quantiles).all()

    forecast_index = pd.date_range(
        start=history.index.max()
        + pd.Timedelta(hours=1),
        periods=forecast_horizon,
        freq="h"
    )

    forecast = pd.DataFrame({
        "Lower_80_kW": quantiles[0, :, 0],
        "Forecast": quantiles[0, :, 1],
        "Upper_80_kW": quantiles[0, :, 2]
    }, index=forecast_index)

    forecast.index.name = "Datetime"

    forecast["Horizon"] = np.arange(
        1, forecast_horizon + 1
    )

    forecast["Context_Length"] = context_length

    forecast["Forecast_Origin"] = history.index.max()

    forecast["Context_Start"] = (
        context_series.index.min()
    )

    forecast["Context_End"] = (
        context_series.index.max()
    )

    forecast["Interval_Width"] = (
        forecast["Upper_80_kW"]
        - forecast["Lower_80_kW"]
    )

    return forecast, inference_seconds


# 3. Initialise validation result containers

chronos_validation_records = []

chronos_daily_validation_records = []

chronos_validation_predictions = {}

chronos_validation_checkpoint = (
    OUTPUT_DIR / "chronos_validation_checkpoint.pkl"
)

# 4. Evaluate each context length

for context_length in chronos_context_lengths:

    configuration_start = time.time()

    configuration_forecasts = []

    configuration_inference_times = []

    print("\n" + "-" * 70)

    print(
        f"CONTEXT LENGTH: {context_length:,} HOURS "
        f"({context_length / 24:.2f} days)"
    )

    print("-" * 70)

    # Rolling-origin validation

    for start in range(
        0,
        len(chronos_validation),
        CHRONOS_FORECAST_HORIZON
    ):

        origin_number = (
            start // CHRONOS_FORECAST_HORIZON + 1
        )

        # Include only observations available
        # before the current forecast period

        history = pd.concat([
            chronos_development,
            chronos_validation.iloc[:start]
        ])

        actual = chronos_validation.iloc[
            start:
            start + CHRONOS_FORECAST_HORIZON
        ]

        assert len(actual) == 24

        assert history.index.max() < actual.index.min()

        assert (
            history.index.max()
            + pd.Timedelta(hours=1)
            == actual.index.min()
        )

        # Generate the complete 24-hour forecast
        # before observing the actual outcomes

        forecast, inference_seconds = (
            generate_chronos_forecast(
                history=history,
                context_length=context_length,
                forecast_horizon=24
            )
        )

        assert forecast.index.equals(actual.index)

        assert (
            forecast["Context_End"]
            < forecast.index
        ).all()

        assert (
            forecast["Context_End"]
            < chronos_test.index.min()
        ).all()

        # Attach actual observations for evaluation

        forecast["Actual"] = actual.to_numpy()

        forecast["Error"] = (
            forecast["Actual"]
            - forecast["Forecast"]
        )

        forecast["Covered"] = (
            (forecast["Actual"] >= forecast["Lower_80_kW"])
            &
            (forecast["Actual"] <= forecast["Upper_80_kW"])
        )

        forecast["Quantile_Crossing"] = (
            (forecast["Lower_80_kW"] > forecast["Forecast"])
            |
            (forecast["Forecast"] > forecast["Upper_80_kW"])
        )

        # Interval score: lower values are preferable

        forecast["Interval_Score"] = (
            forecast["Interval_Width"]
            + (2 / chronos_interval_alpha)
            * np.maximum(
                forecast["Lower_80_kW"]
                - forecast["Actual"],
                0
            )
            + (2 / chronos_interval_alpha)
            * np.maximum(
                forecast["Actual"]
                - forecast["Upper_80_kW"],
                0
            )
        )

        daily_metrics = evaluate_forecast(
            forecast["Actual"],
            forecast["Forecast"]
        )

        chronos_daily_validation_records.append({
            "Context_Length": context_length,
            "Origin_Number": origin_number,
            "Forecast_Origin": history.index.max(),
            "Forecast_Date": actual.index.min().date(),
            **daily_metrics,
            "Coverage (%)": (
                forecast["Covered"].mean() * 100
            ),
            "Mean_Interval_Width": (
                forecast["Interval_Width"].mean()
            ),
            "Inference_Seconds": inference_seconds
        })

        configuration_forecasts.append(forecast)

        configuration_inference_times.append(
            inference_seconds
        )

        print(
            f"Origin {origin_number:02d}/14 | "
            f"{actual.index.min().date()} | "
            f"RMSE: {daily_metrics['RMSE']:.4f} | "
            f"Inference: {inference_seconds:.2f}s"
        )

    # 5. Consolidate configuration forecasts

    validation_forecast = pd.concat(
        configuration_forecasts
    ).sort_index()

    assert len(validation_forecast) == 336

    assert validation_forecast.index.equals(
        chronos_validation.index
    )

    assert validation_forecast.notna().all().all()

    assert validation_forecast.index.is_unique

    np.testing.assert_allclose(
        validation_forecast["Actual"].to_numpy(),
        chronos_validation.to_numpy()
    )

    quantile_crossings = int(
        validation_forecast["Quantile_Crossing"].sum()
    )

    negative_forecasts = int(
        (validation_forecast["Forecast"] < 0).sum()
    )

    negative_lower_bounds = int(
        (validation_forecast["Lower_80_kW"] < 0).sum()
    )

    metrics = evaluate_forecast(
        validation_forecast["Actual"],
        validation_forecast["Forecast"]
    )

    configuration_seconds = (
        time.time() - configuration_start
    )

    # A configuration with crossed quantiles
    # is flagged as ineligible

    eligible = (
        quantile_crossings == 0
        and np.isfinite(metrics["RMSE"])
    )

    configuration_record = {
        "Context_Length": context_length,
        "Context_Days": context_length / 24,
        "Forecast_Origins": 14,
        "Forecast_Observations": 336,
        **metrics,
        "Coverage (%)": (
            validation_forecast["Covered"].mean() * 100
        ),
        "Coverage_Gap_pp": (
            validation_forecast["Covered"].mean()
            * 100 - 80
        ),
        "Mean_Interval_Width": (
            validation_forecast["Interval_Width"].mean()
        ),
        "Mean_Interval_Score": (
            validation_forecast["Interval_Score"].mean()
        ),
        "Mean_Error": (
            validation_forecast["Error"].mean()
        ),
        "Negative_Forecasts": negative_forecasts,
        "Negative_Lower_Bounds": negative_lower_bounds,
        "Quantile_Crossings": quantile_crossings,
        "Mean_Inference_Seconds": np.mean(
            configuration_inference_times
        ),
        "Total_Inference_Seconds": np.sum(
            configuration_inference_times
        ),
        "Configuration_Seconds": configuration_seconds,
        "Eligible": eligible
    }

    chronos_validation_records.append(
        configuration_record
    )

    chronos_validation_predictions[
        context_length
    ] = validation_forecast

    # 6. Save checkpoint after each configuration

    pd.to_pickle(
        {
            "Model_ID": chronos_model_id,
            "Package_Version": chronos_package_version,
            "Context_Lengths": chronos_context_lengths,
            "Completed_Contexts": list(
                chronos_validation_predictions.keys()
            ),
            "Validation_Records": (
                chronos_validation_records
            ),
            "Daily_Records": (
                chronos_daily_validation_records
            ),
            "Predictions": (
                chronos_validation_predictions
            )
        },
        chronos_validation_checkpoint
    )

    pd.DataFrame(
        chronos_validation_records
    ).to_csv(
        OUTPUT_DIR
        / "chronos_validation_progress.csv",
        index=False
    )

    print("\nCONFIGURATION SUMMARY")

    print("MAE:", round(metrics["MAE"], 4))
    print("RMSE:", round(metrics["RMSE"], 4))
    print("MAPE:", round(metrics["MAPE (%)"], 4), "%")
    print("sMAPE:", round(metrics["sMAPE (%)"], 4), "%")

    print(
        "Empirical coverage:",
        round(
            configuration_record["Coverage (%)"],
            4
        ),
        "%"
    )

    print(
        "Mean interval width:",
        round(
            configuration_record["Mean_Interval_Width"],
            4
        ),
        "kW"
    )

    print("Quantile crossings:", quantile_crossings)
    print("Negative forecasts:", negative_forecasts)
    print("Eligible:", eligible)

    print(
        "Configuration time:",
        round(configuration_seconds, 2),
        "seconds"
    )

    print("Checkpoint saved: Yes")

    gc.collect()


# 7. Rank context configurations

chronos_validation_results = (
    pd.DataFrame(chronos_validation_records)
    .set_index("Context_Length")
    .sort_values(["RMSE", "MAE"])
)

chronos_daily_validation_results = pd.DataFrame(
    chronos_daily_validation_records
)

chronos_eligible_results = (
    chronos_validation_results.loc[
        chronos_validation_results["Eligible"]
    ]
)

assert len(chronos_validation_results) == 6

assert len(chronos_daily_validation_results) == 84

assert not chronos_eligible_results.empty

chronos_selected_context = int(
    chronos_eligible_results.index[0]
)

chronos_validation_results["Selected"] = (
    chronos_validation_results.index
    == chronos_selected_context
)

chronos_selected_validation_forecast = (
    chronos_validation_predictions[
        chronos_selected_context
    ].copy()
)

print("\n" + "=" * 70)
print("CHRONOS VALIDATION RESULTS – RANKED BY RMSE")
print("=" * 70)

display(
    chronos_validation_results[
        [
            "Context_Days",
            "MAE",
            "RMSE",
            "MAPE (%)",
            "sMAPE (%)",
            "Coverage (%)",
            "Mean_Interval_Width",
            "Mean_Interval_Score",
            "Mean_Inference_Seconds",
            "Eligible",
            "Selected"
        ]
    ].round(4)
)

# 8. Compare against the initial 512-hour context

chronos_initial_context_rmse = (
    chronos_validation_results.loc[512, "RMSE"]
)

chronos_selected_rmse = (
    chronos_validation_results.loc[
        chronos_selected_context, "RMSE"
    ]
)

chronos_context_improvement = (
    (
        chronos_initial_context_rmse
        - chronos_selected_rmse
    )
    / chronos_initial_context_rmse
    * 100
)

print("\nSELECTED CONTEXT CONFIGURATION")

print(
    "Selected context length:",
    chronos_selected_context,
    "hours"
)

print(
    "Historical coverage:",
    round(chronos_selected_context / 24, 4),
    "days"
)

print(
    "Selected validation RMSE:",
    round(chronos_selected_rmse, 4)
)

print(
    "Initial 512-hour validation RMSE:",
    round(chronos_initial_context_rmse, 4)
)

print(
    "RMSE improvement over 512-hour context:",
    round(chronos_context_improvement, 4),
    "%"
)

# 9. Save validation results and selected configuration

chronos_validation_results.to_csv(
    OUTPUT_DIR / "chronos_validation_results.csv"
)

chronos_daily_validation_results.to_csv(
    OUTPUT_DIR / "chronos_daily_validation_results.csv",
    index=False
)

pd.to_pickle(
    chronos_validation_predictions,
    OUTPUT_DIR / "chronos_validation_predictions.pkl"
)

chronos_selected_validation_forecast.to_csv(
    OUTPUT_DIR
    / "chronos_selected_validation_forecast.csv"
)

chronos_all_validation_forecasts = pd.concat(
    chronos_validation_predictions,
    names=["Context_Configuration", "Datetime"]
)

chronos_all_validation_forecasts.to_csv(
    OUTPUT_DIR / "chronos_all_validation_forecasts.csv"
)

chronos_selected_configuration = {
    "Model_ID": chronos_model_id,
    "Package_Version": chronos_package_version,
    "Selected_Context_Length": chronos_selected_context,
    "Candidate_Context_Lengths": chronos_context_lengths,
    "Forecast_Horizon": 24,
    "Point_Forecast": "Median",
    "Quantile_Levels": chronos_quantile_levels,
    "Nominal_Interval_Coverage": 0.80,
    "Selection_Criterion": "Minimum validation RMSE",
    "Validation_RMSE": float(chronos_selected_rmse),
    "Validation_Start": chronos_validation.index.min(),
    "Validation_End": chronos_validation.index.max(),
    "Fine_Tuned": False,
    "Test_Used_For_Selection": False
}

pd.to_pickle(
    chronos_selected_configuration,
    MODEL_DIR / "chronos_selected_configuration.pkl"
)

# 10. Visualise context-length performance

chronos_plot_results = (
    chronos_validation_results.sort_index()
)

context_labels = [
    str(length)
    for length in chronos_plot_results.index
]

bar_colors = [
    "seagreen" if length == chronos_selected_context
    else "steelblue"
    for length in chronos_plot_results.index
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

# RMSE comparison

bars = axes[0, 0].bar(
    context_labels,
    chronos_plot_results["RMSE"],
    color=bar_colors
)

axes[0, 0].bar_label(
    bars,
    fmt="%.4f",
    padding=3,
    fontsize=9
)

axes[0, 0].set_title(
    "Validation RMSE by Context Length"
)

axes[0, 0].set_xlabel("Context Length (Hours)")
axes[0, 0].set_ylabel("RMSE (kW)")
axes[0, 0].set_ylim(
    0,
    chronos_plot_results["RMSE"].max() * 1.18
)

# MAE comparison

bars = axes[0, 1].bar(
    context_labels,
    chronos_plot_results["MAE"],
    color=bar_colors
)

axes[0, 1].bar_label(
    bars,
    fmt="%.4f",
    padding=3,
    fontsize=9
)

axes[0, 1].set_title(
    "Validation MAE by Context Length"
)

axes[0, 1].set_xlabel("Context Length (Hours)")
axes[0, 1].set_ylabel("MAE (kW)")
axes[0, 1].set_ylim(
    0,
    chronos_plot_results["MAE"].max() * 1.18
)

# Prediction interval coverage

axes[1, 0].bar(
    context_labels,
    chronos_plot_results["Coverage (%)"],
    color=bar_colors
)

axes[1, 0].axhline(
    80,
    color="red",
    linestyle="--",
    label="Nominal 80% Coverage"
)

axes[1, 0].set_title(
    "Empirical Prediction Interval Coverage"
)

axes[1, 0].set_xlabel("Context Length (Hours)")
axes[1, 0].set_ylabel("Coverage (%)")
axes[1, 0].set_ylim(0, 105)
axes[1, 0].legend()

# Inference time

axes[1, 1].bar(
    context_labels,
    chronos_plot_results["Mean_Inference_Seconds"],
    color=bar_colors
)

axes[1, 1].set_title(
    "Mean Inference Time by Context Length"
)

axes[1, 1].set_xlabel("Context Length (Hours)")
axes[1, 1].set_ylabel("Seconds per 24-Hour Forecast")

for ax in axes.flat:
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

fig.suptitle(
    "Chronos-Bolt Small: Validation Context Optimisation",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_context_length_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 11. Plot selected validation forecast

fig, ax = plt.subplots(figsize=(17, 6))

ax.fill_between(
    chronos_selected_validation_forecast.index,
    chronos_selected_validation_forecast["Lower_80_kW"],
    chronos_selected_validation_forecast["Upper_80_kW"],
    color="steelblue",
    alpha=0.20,
    label="Nominal 80% Prediction Interval"
)

ax.plot(
    chronos_selected_validation_forecast.index,
    chronos_selected_validation_forecast["Actual"],
    color="black",
    linewidth=1.2,
    label="Actual Demand"
)

ax.plot(
    chronos_selected_validation_forecast.index,
    chronos_selected_validation_forecast["Forecast"],
    color="darkorange",
    linewidth=1.5,
    label="Chronos Median Forecast"
)

ax.set_title(
    "Chronos Rolling-Origin Validation Forecasts "
    f"({chronos_selected_context}-Hour Context)",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Date")
ax.set_ylabel("Global Active Power (kW)")
ax.legend()
ax.grid(alpha=0.25)

fig.autofmt_xdate()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_selected_validation_forecast.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 12. Final validation integrity checks

assert len(chronos_all_validation_forecasts) == 2016

assert len(chronos_validation_predictions) == 6

assert chronos_validation_results["Selected"].sum() == 1

assert chronos_all_validation_forecasts.notna().all().all()

assert (
    chronos_all_validation_forecasts["Context_End"]
    < chronos_test.index.min()
).all()

assert (
    chronos_all_validation_forecasts["Context_End"]
    < chronos_all_validation_forecasts.index
    .get_level_values("Datetime")
).all()

gc.collect()

print("\n" + "=" * 70)
print("FINAL CHRONOS VALIDATION VERIFICATION")
print("=" * 70)

print("Context configurations evaluated:", 6)

print(
    "Eligible configurations:",
    len(chronos_eligible_results)
)

print(
    "Completed rolling forecast origins:",
    len(chronos_daily_validation_results)
)

print(
    "Total hourly validation forecasts:",
    len(chronos_all_validation_forecasts)
)

print("Selected context:", chronos_selected_context)

print(
    "Selected validation RMSE:",
    round(chronos_selected_rmse, 4)
)

print("Missing forecast values: 0")

print(
    "Total quantile crossings:",
    int(
        chronos_all_validation_forecasts[
            "Quantile_Crossing"
        ].sum()
    )
)

print(
    "Total negative point forecasts:",
    int(
        (
            chronos_all_validation_forecasts["Forecast"]
            < 0
        ).sum()
    )
)

print("Forecast-origin alignment: Passed")
print("Future observations supplied as inputs: 0")
print("Test observations supplied as inputs: 0")
print("Test forecasts generated: 0")
print("Foundation model fine-tuned: No")
print("Existing models retrained: 0")
print("Validation checkpoint saved: Yes")
print("Validation results saved: Yes")
print("Selected configuration saved: Yes")
print("Figures saved: 2")

print(
    "Available RAM:",
    round(psutil.virtual_memory().available / 1024**3, 2),
    "GB"
)

print(
    "\nTotal execution time:",
    round((time.time() - step66_start) / 60, 2),
    "minutes"
)

print("\nSTEP 66.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 218 (zero-based) =====
# Step 67.2 – Chronos rolling-origin test forecasting

import time
import gc
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

step67_start = time.time()

print("=" * 70)
print("CHRONOS ROLLING-ORIGIN TEST FORECASTING")
print("=" * 70)

# 1. Restore the validation-selected configuration

chronos_selected_configuration = pd.read_pickle(
    MODEL_DIR / "chronos_selected_configuration.pkl"
)

chronos_selected_context = int(
    chronos_selected_configuration[
        "Selected_Context_Length"
    ]
)

CHRONOS_FORECAST_HORIZON = 24

chronos_quantile_levels = [0.1, 0.5, 0.9]

chronos_interval_alpha = 0.20

assert chronos_selected_context == 512

assert (
    chronos_selected_configuration["Model_ID"]
    == chronos_model_id
)

assert (
    chronos_selected_configuration["Package_Version"]
    == chronos_package_version
)

assert not chronos_selected_configuration[
    "Test_Used_For_Selection"
]

assert not chronos_selected_configuration["Fine_Tuned"]

# 2. Restore and verify forecasting datasets

chronos_train = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

chronos_test = pd.read_pickle(
    DATA_DIR / "test_dataset.pkl"
)

assert len(chronos_train) == 34230
assert len(chronos_test) == 336

assert chronos_train.notna().all()
assert chronos_test.notna().all()

assert chronos_train.index.is_unique
assert chronos_test.index.is_unique

assert chronos_train.index.is_monotonic_increasing
assert chronos_test.index.is_monotonic_increasing

assert (
    chronos_train.index.max()
    + pd.Timedelta(hours=1)
    == chronos_test.index.min()
)

chronos_test_origins = (
    len(chronos_test)
    // CHRONOS_FORECAST_HORIZON
)

assert chronos_test_origins == 14

chronos_pipeline.model.eval()

print("\nTEST FORECASTING CONFIGURATION")

print("Model:", chronos_model_id)
print("Device:", chronos_device)
print("Selected context:", chronos_selected_context)
print("Training observations:", len(chronos_train))
print("Test observations:", len(chronos_test))
print("Test start:", chronos_test.index.min())
print("Test end:", chronos_test.index.max())
print("Forecast horizon:", CHRONOS_FORECAST_HORIZON)
print("Rolling forecast origins:", chronos_test_origins)
print("Nominal prediction interval coverage: 80%")
print("Dataset-specific fine-tuning: No")

# 3. Initialise test result containers

chronos_test_forecast_blocks = []

chronos_daily_test_records = []

chronos_test_origin_records = []

chronos_test_inference_times = []

print("\n" + "-" * 70)
print("GENERATING ROLLING 24-HOUR TEST FORECASTS")
print("-" * 70)

# 4. Generate rolling-origin test forecasts

for start in range(
    0,
    len(chronos_test),
    CHRONOS_FORECAST_HORIZON
):

    origin_number = (
        start // CHRONOS_FORECAST_HORIZON + 1
    )

    # Only observations available before the
    # current forecast period are included

    history = pd.concat([
        chronos_train,
        chronos_test.iloc[:start]
    ])

    actual = chronos_test.iloc[
        start:
        start + CHRONOS_FORECAST_HORIZON
    ]

    assert len(actual) == 24

    assert len(history) == (
        len(chronos_train) + start
    )

    assert history.index.is_unique

    assert history.index.max() < actual.index.min()

    assert (
        history.index.max()
        + pd.Timedelta(hours=1)
        == actual.index.min()
    )

    # Verify the exact historical context

    context_history = history.iloc[
        -chronos_selected_context:
    ]

    assert len(context_history) == 512

    assert context_history.notna().all()

    expected_context_index = pd.date_range(
        end=history.index.max(),
        periods=chronos_selected_context,
        freq="h"
    )

    assert context_history.index.equals(
        expected_context_index
    )

    # Generate all 24 predictions before attaching
    # actual observations for evaluation

    forecast, inference_seconds = (
        generate_chronos_forecast(
            history=history,
            context_length=chronos_selected_context,
            forecast_horizon=24
        )
    )

    assert forecast.index.equals(actual.index)

    assert (
        forecast["Context_End"]
        < forecast.index
    ).all()

    assert (
        forecast["Context_Length"] == 512
    ).all()

    assert (
        forecast["Context_Start"]
        == context_history.index.min()
    ).all()

    assert (
        forecast["Context_End"]
        == context_history.index.max()
    ).all()

    # Attach observed outcomes for evaluation

    forecast["Actual"] = actual.to_numpy()

    forecast["Origin_Number"] = origin_number

    forecast["Error"] = (
        forecast["Actual"]
        - forecast["Forecast"]
    )

    forecast["Absolute_Error"] = (
        forecast["Error"].abs()
    )

    forecast["Squared_Error"] = (
        forecast["Error"] ** 2
    )

    forecast["Covered"] = (
        (forecast["Actual"] >= forecast["Lower_80_kW"])
        &
        (forecast["Actual"] <= forecast["Upper_80_kW"])
    )

    forecast["Quantile_Crossing"] = (
        (forecast["Lower_80_kW"] > forecast["Forecast"])
        |
        (forecast["Forecast"] > forecast["Upper_80_kW"])
    )

    assert not forecast["Quantile_Crossing"].any()

    # Calculate interval score

    forecast["Interval_Score"] = (
        forecast["Interval_Width"]
        + (2 / chronos_interval_alpha)
        * np.maximum(
            forecast["Lower_80_kW"]
            - forecast["Actual"],
            0
        )
        + (2 / chronos_interval_alpha)
        * np.maximum(
            forecast["Actual"]
            - forecast["Upper_80_kW"],
            0
        )
    )

    # Daily forecasting accuracy

    daily_metrics = evaluate_forecast(
        forecast["Actual"],
        forecast["Forecast"]
    )

    chronos_daily_test_records.append({
        "Origin_Number": origin_number,
        "Forecast_Origin": history.index.max(),
        "Forecast_Date": actual.index.min().date(),
        "Context_Length": chronos_selected_context,
        "Forecast_Observations": len(forecast),
        **daily_metrics,
        "Coverage (%)": (
            forecast["Covered"].mean() * 100
        ),
        "Mean_Interval_Width": (
            forecast["Interval_Width"].mean()
        ),
        "Mean_Interval_Score": (
            forecast["Interval_Score"].mean()
        ),
        "Inference_Seconds": inference_seconds
    })

    # Record forecast-origin integrity

    chronos_test_origin_records.append({
        "Origin_Number": origin_number,
        "Forecast_Origin": history.index.max(),
        "History_Observations": len(history),
        "Previously_Observed_Test_Hours": start,
        "Context_Length": len(context_history),
        "Context_Start": context_history.index.min(),
        "Context_End": context_history.index.max(),
        "Forecast_Start": forecast.index.min(),
        "Forecast_End": forecast.index.max(),
        "Forecast_Observations": len(forecast),
        "Leakage_Free": (
            context_history.index.max()
            < forecast.index.min()
        )
    })

    chronos_test_forecast_blocks.append(
        forecast
    )

    chronos_test_inference_times.append(
        inference_seconds
    )

    print(
        f"Origin {origin_number:02d}/14 | "
        f"{actual.index.min().date()} | "
        f"RMSE: {daily_metrics['RMSE']:.4f} | "
        f"Coverage: {forecast['Covered'].mean() * 100:.2f}% | "
        f"Inference: {inference_seconds:.4f}s"
    )

# 5. Consolidate test forecasts

chronos_test_forecasts = pd.concat(
    chronos_test_forecast_blocks
).sort_index()

chronos_daily_test_results = pd.DataFrame(
    chronos_daily_test_records
)

chronos_test_origin_checks = pd.DataFrame(
    chronos_test_origin_records
)

assert len(chronos_test_forecasts) == 336

assert len(chronos_daily_test_results) == 14

assert len(chronos_test_origin_checks) == 14

assert chronos_test_forecasts.index.equals(
    chronos_test.index
)

assert chronos_test_forecasts.index.is_unique

assert chronos_test_forecasts.notna().all().all()

assert chronos_test_origin_checks[
    "Leakage_Free"
].all()

assert (
    chronos_test_forecasts["Context_Length"]
    == chronos_selected_context
).all()

np.testing.assert_allclose(
    chronos_test_forecasts["Actual"].to_numpy(),
    chronos_test.to_numpy()
)

assert np.isfinite(
    chronos_test_forecasts[
        [
            "Forecast",
            "Lower_80_kW",
            "Upper_80_kW"
        ]
    ].to_numpy()
).all()

# 6. Extract point forecasts and prediction intervals

chronos_forecast = (
    chronos_test_forecasts["Forecast"].copy()
)

chronos_forecast.name = "Chronos_Bolt_Small"

chronos_lower = (
    chronos_test_forecasts["Lower_80_kW"].copy()
)

chronos_upper = (
    chronos_test_forecasts["Upper_80_kW"].copy()
)

# 7. Calculate preliminary overall test metrics

chronos_test_metrics = evaluate_forecast(
    chronos_test,
    chronos_forecast
)

chronos_preliminary_test_summary = pd.DataFrame(
    [{
        "Model": "Chronos_Bolt_Small",
        "Context_Length": chronos_selected_context,
        "Forecast_Origins": 14,
        "Forecast_Observations": 336,
        **chronos_test_metrics,
        "Coverage (%)": (
            chronos_test_forecasts["Covered"].mean()
            * 100
        ),
        "Mean_Interval_Width": (
            chronos_test_forecasts[
                "Interval_Width"
            ].mean()
        ),
        "Mean_Interval_Score": (
            chronos_test_forecasts[
                "Interval_Score"
            ].mean()
        ),
        "Mean_Error": (
            chronos_test_forecasts["Error"].mean()
        ),
        "Mean_Inference_Seconds": np.mean(
            chronos_test_inference_times
        ),
        "Total_Inference_Seconds": np.sum(
            chronos_test_inference_times
        ),
        "Negative_Forecasts": int(
            (chronos_forecast < 0).sum()
        ),
        "Negative_Lower_Bounds": int(
            (chronos_lower < 0).sum()
        ),
        "Quantile_Crossings": int(
            chronos_test_forecasts[
                "Quantile_Crossing"
            ].sum()
        )
    }]
).set_index("Model")

print("\n" + "=" * 70)
print("PRELIMINARY CHRONOS TEST RESULTS")
print("=" * 70)

display(
    chronos_preliminary_test_summary.T.round(4)
)

print("\nDAILY TEST FORECASTING RESULTS")

display(
    chronos_daily_test_results[
        [
            "Origin_Number",
            "Forecast_Date",
            "MAE",
            "RMSE",
            "MAPE (%)",
            "sMAPE (%)",
            "Coverage (%)",
            "Inference_Seconds"
        ]
    ].round(4)
)

# 8. Verify alignment with previous models

chronos_reference_forecasts = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

assert chronos_reference_forecasts.index.equals(
    chronos_forecast.index
)

np.testing.assert_allclose(
    chronos_reference_forecasts["Actual"].to_numpy(),
    chronos_test.to_numpy()
)

print("\nREFERENCE FORECAST ALIGNMENT: PASSED")

# 9. Save Chronos test results separately

chronos_test_forecasts.to_csv(
    OUTPUT_DIR / "chronos_test_forecasts.csv"
)

chronos_daily_test_results.to_csv(
    OUTPUT_DIR / "chronos_daily_test_results.csv",
    index=False
)

chronos_test_origin_checks.to_csv(
    OUTPUT_DIR / "chronos_test_origin_checks.csv",
    index=False
)

chronos_preliminary_test_summary.to_csv(
    OUTPUT_DIR / "chronos_preliminary_test_summary.csv"
)

pd.to_pickle(
    chronos_forecast,
    OUTPUT_DIR / "chronos_forecast.pkl"
)

pd.to_pickle(
    chronos_test_forecasts,
    OUTPUT_DIR / "chronos_test_forecasts.pkl"
)

# 10. Visualise the complete test forecast

fig, ax = plt.subplots(figsize=(18, 6))

ax.fill_between(
    chronos_test_forecasts.index,
    chronos_test_forecasts["Lower_80_kW"],
    chronos_test_forecasts["Upper_80_kW"],
    color="steelblue",
    alpha=0.20,
    label="Nominal 80% Prediction Interval"
)

ax.plot(
    chronos_test_forecasts.index,
    chronos_test_forecasts["Actual"],
    color="black",
    linewidth=1.2,
    label="Actual Demand"
)

ax.plot(
    chronos_test_forecasts.index,
    chronos_test_forecasts["Forecast"],
    color="darkorange",
    linewidth=1.5,
    label="Chronos Median Forecast"
)

ax.set_title(
    "Chronos-Bolt Small: Rolling-Origin Test Forecasts "
    "(512-Hour Context)",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Date")
ax.set_ylabel("Global Active Power (kW)")

ax.legend(loc="upper right")
ax.grid(alpha=0.25)

fig.autofmt_xdate()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_test_forecast_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 11. Visualise daily test RMSE

fig, ax = plt.subplots(figsize=(14, 5))

daily_labels = pd.to_datetime(
    chronos_daily_test_results["Forecast_Date"]
).dt.strftime("%d %b")

bars = ax.bar(
    daily_labels,
    chronos_daily_test_results["RMSE"],
    color="steelblue",
    edgecolor="white"
)

ax.bar_label(
    bars,
    fmt="%.3f",
    padding=3,
    fontsize=9
)

ax.axhline(
    chronos_test_metrics["RMSE"],
    color="darkorange",
    linestyle="--",
    linewidth=2,
    label="Overall Test RMSE"
)

ax.set_title(
    "Chronos-Bolt Small: Daily Test Forecast RMSE",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Forecast Date")
ax.set_ylabel("RMSE (kW)")

ax.set_ylim(
    0,
    chronos_daily_test_results["RMSE"].max() * 1.20
)

ax.legend()
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_daily_test_rmse.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 12. Final verification

gc.collect()

print("\n" + "=" * 70)
print("FINAL CHRONOS TEST FORECAST VERIFICATION")
print("=" * 70)

print("Model:", chronos_model_id)
print("Selected context:", chronos_selected_context)
print("Context selection changed: No")
print("Forecast horizon: 24")

print(
    "Completed rolling forecast origins:",
    len(chronos_daily_test_results)
)

print(
    "Total hourly test forecasts:",
    len(chronos_test_forecasts)
)

print(
    "Missing forecast values:",
    int(chronos_forecast.isna().sum())
)

print(
    "Negative point forecasts:",
    int((chronos_forecast < 0).sum())
)

print(
    "Negative lower bounds:",
    int((chronos_lower < 0).sum())
)

print(
    "Quantile crossings:",
    int(
        chronos_test_forecasts[
            "Quantile_Crossing"
        ].sum()
    )
)

print(
    "Leakage-free forecast origins:",
    int(
        chronos_test_origin_checks[
            "Leakage_Free"
        ].sum()
    )
)

print("Forecast-origin alignment: Passed")
print("Reference model alignment: Passed")
print("Future observations supplied as inputs: 0")
print("Foundation model fine-tuned: No")
print("Existing models retrained: 0")
print("Existing consolidated results overwritten: No")
print("Test forecast files saved: 6")
print("Figures saved: 2")

print(
    "Available RAM:",
    round(psutil.virtual_memory().available / 1024**3, 2),
    "GB"
)

print(
    "\nTotal execution time:",
    round(time.time() - step67_start, 2),
    "seconds"
)

print("\nSTEP 67.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 221 (zero-based) =====
# Step 68.2 – Chronos accuracy, uncertainty evaluation
# and consolidated model comparison

import time
import gc
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

step68_start = time.time()

print("=" * 70)
print("CHRONOS ACCURACY AND PREDICTION INTERVAL EVALUATION")
print("=" * 70)

# 1. Restore saved datasets and forecasting results

chronos_test = pd.read_pickle(
    DATA_DIR / "test_dataset.pkl"
)

chronos_test_forecasts = pd.read_pickle(
    OUTPUT_DIR / "chronos_test_forecasts.pkl"
)

chronos_selected_configuration = pd.read_pickle(
    MODEL_DIR / "chronos_selected_configuration.pkl"
)

chronos_preliminary_test_summary = pd.read_csv(
    OUTPUT_DIR / "chronos_preliminary_test_summary.csv",
    index_col=0
)

forecast_results = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

chronos_model_name = "Chronos_Bolt_Small"

chronos_selected_context = int(
    chronos_selected_configuration[
        "Selected_Context_Length"
    ]
)

assert chronos_selected_context == 512

assert len(chronos_test) == 336

assert chronos_test_forecasts.index.equals(
    chronos_test.index
)

assert forecast_results.index.equals(
    chronos_test.index
)

assert chronos_test_forecasts.notna().all().all()

np.testing.assert_allclose(
    chronos_test_forecasts["Actual"].to_numpy(),
    chronos_test.to_numpy()
)

np.testing.assert_allclose(
    forecast_results["Actual"].to_numpy(),
    chronos_test.to_numpy()
)

assert not chronos_selected_configuration[
    "Test_Used_For_Selection"
]

assert not chronos_selected_configuration[
    "Fine_Tuned"
]

print("\nDATASET AND FORECAST VERIFICATION")

print("Test observations:", len(chronos_test))
print("Selected context:", chronos_selected_context)
print("Test forecast alignment: Passed")
print("Reference forecast alignment: Passed")

# 2. Establish operational model comparison

expected_reference_models = [
    "Naive",
    "Seasonal_Naive",
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "Mean",
    "Drift",
    "SARIMA_AIC_Selected",
    "SARIMA_Matched_90Day",
    "SARIMAX_Calendar_90Day",
    "SARIMAX_Historical_90Day",
    "XGBoost_Lags",
    "XGBoost_Calendar",
    "XGBoost_Rolling",
    "XGBoost_Historical_Measured"
]

missing_reference_models = [
    model for model in expected_reference_models
    if model not in forecast_results.columns
]

assert not missing_reference_models, (
    f"Missing reference models: {missing_reference_models}"
)

previous_forecast_results = forecast_results.copy(
    deep=True
)

chronos_forecast = (
    chronos_test_forecasts["Forecast"].copy()
)

chronos_forecast.name = chronos_model_name

forecast_results[chronos_model_name] = (
    chronos_forecast
)

operational_models = (
    expected_reference_models
    + [chronos_model_name]
)

assert len(operational_models) == 16

assert forecast_results[
    operational_models
].notna().all().all()

assert np.isfinite(
    forecast_results[
        operational_models
    ].to_numpy()
).all()

# Verify previous forecasts have not changed

pd.testing.assert_frame_equal(
    previous_forecast_results.drop(
        columns=[chronos_model_name],
        errors="ignore"
    ),
    forecast_results[
        previous_forecast_results.drop(
            columns=[chronos_model_name],
            errors="ignore"
        ).columns
    ]
)

print("\nOPERATIONAL MODEL CONFIGURATION")

print("Existing operational models:", 15)
print("Chronos models added:", 1)
print("Total operational models:", 16)
print("Conditional models included: 0")
print("Previous forecasts preserved: Yes")

# 3. Recalculate common accuracy metrics

chronos_comparison_records = []

for model in operational_models:

    metrics = evaluate_forecast(
        chronos_test,
        forecast_results[model]
    )

    if model in [
        "Naive",
        "Seasonal_Naive",
        "Weekly_Naive",
        "Mean",
        "Drift"
    ]:
        model_family = "Benchmark"

    elif model.startswith("XGBoost"):
        model_family = "Feature-Based"

    elif model.startswith("Chronos"):
        model_family = "Foundation"

    else:
        model_family = "Statistical"

    chronos_comparison_records.append({
        "Model": model,
        "Model_Family": model_family,
        "Forecast_Observations": len(chronos_test),
        **metrics
    })

chronos_model_comparison = (
    pd.DataFrame(chronos_comparison_records)
    .set_index("Model")
    .sort_values(["RMSE", "MAE"])
)

chronos_model_comparison["RMSE_Rank"] = (
    chronos_model_comparison["RMSE"]
    .rank(method="min")
    .astype(int)
)

chronos_model_comparison["MAE_Rank"] = (
    chronos_model_comparison["MAE"]
    .rank(method="min")
    .astype(int)
)

chronos_model_comparison["MAPE_Rank"] = (
    chronos_model_comparison["MAPE (%)"]
    .rank(method="min")
    .astype(int)
)

chronos_model_comparison["sMAPE_Rank"] = (
    chronos_model_comparison["sMAPE (%)"]
    .rank(method="min")
    .astype(int)
)

chronos_test_metrics = evaluate_forecast(
    chronos_test,
    chronos_forecast
)

# Verify consistency with Step 67

metric_columns = [
    "MAE",
    "RMSE",
    "MAPE (%)",
    "sMAPE (%)"
]

for metric in metric_columns:

    np.testing.assert_allclose(
        chronos_test_metrics[metric],
        chronos_preliminary_test_summary.loc[
            chronos_model_name, metric
        ],
        rtol=1e-7,
        atol=1e-8
    )

print("\n" + "=" * 70)
print("CONSOLIDATED OPERATIONAL MODEL COMPARISON")
print("=" * 70)

display(
    chronos_model_comparison[
        [
            "Model_Family",
            "MAE",
            "RMSE",
            "MAPE (%)",
            "sMAPE (%)",
            "RMSE_Rank"
        ]
    ].round(4)
)

# 4. Quantify Chronos improvement over other models

chronos_improvement_records = []

for model in expected_reference_models:

    reference_metrics = (
        chronos_model_comparison.loc[model]
    )

    improvement_record = {
        "Reference_Model": model,
        "Reference_RMSE": reference_metrics["RMSE"],
        "Chronos_RMSE": chronos_test_metrics["RMSE"]
    }

    for metric in metric_columns:

        improvement_record[
            f"{metric}_Improvement_Pct"
        ] = (
            (
                reference_metrics[metric]
                - chronos_test_metrics[metric]
            )
            / reference_metrics[metric]
            * 100
        )

    chronos_improvement_records.append(
        improvement_record
    )

chronos_relative_improvement = (
    pd.DataFrame(chronos_improvement_records)
    .set_index("Reference_Model")
    .sort_values(
        "RMSE_Improvement_Pct",
        ascending=False
    )
)

print("\nCHRONOS RELATIVE ACCURACY IMPROVEMENT")

print("Positive values indicate Chronos improvement.")
print("Negative values indicate poorer Chronos performance.")

display(
    chronos_relative_improvement.round(4)
)

# 5. Identify the strongest model in each family

chronos_family_winners = (
    chronos_model_comparison
    .reset_index()
    .sort_values(["RMSE", "MAE"])
    .groupby("Model_Family", sort=False)
    .head(1)
    .set_index("Model_Family")
    .sort_values("RMSE")
)

print("\nLOWEST TEST RMSE WITHIN EACH MODEL FAMILY")

display(
    chronos_family_winners[
        [
            "Model",
            "MAE",
            "RMSE",
            "MAPE (%)",
            "sMAPE (%)"
        ]
    ].round(4)
)

# 6. Detailed prediction interval evaluation

chronos_interval_results = (
    chronos_test_forecasts.copy()
)

chronos_interval_alpha = 0.20

chronos_interval_results["Below_Lower"] = (
    chronos_interval_results["Actual"]
    < chronos_interval_results["Lower_80_kW"]
)

chronos_interval_results["Above_Upper"] = (
    chronos_interval_results["Actual"]
    > chronos_interval_results["Upper_80_kW"]
)

chronos_interval_results["Covered"] = (
    ~chronos_interval_results["Below_Lower"]
    &
    ~chronos_interval_results["Above_Upper"]
)

chronos_interval_results["Interval_Width"] = (
    chronos_interval_results["Upper_80_kW"]
    - chronos_interval_results["Lower_80_kW"]
)

assert (
    chronos_interval_results["Lower_80_kW"]
    <= chronos_interval_results["Forecast"]
).all()

assert (
    chronos_interval_results["Forecast"]
    <= chronos_interval_results["Upper_80_kW"]
).all()

chronos_interval_results["Interval_Score"] = (
    chronos_interval_results["Interval_Width"]
    + (2 / chronos_interval_alpha)
    * np.maximum(
        chronos_interval_results["Lower_80_kW"]
        - chronos_interval_results["Actual"],
        0
    )
    + (2 / chronos_interval_alpha)
    * np.maximum(
        chronos_interval_results["Actual"]
        - chronos_interval_results["Upper_80_kW"],
        0
    )
)

chronos_covered_count = int(
    chronos_interval_results["Covered"].sum()
)

chronos_below_count = int(
    chronos_interval_results["Below_Lower"].sum()
)

chronos_above_count = int(
    chronos_interval_results["Above_Upper"].sum()
)

assert (
    chronos_covered_count
    + chronos_below_count
    + chronos_above_count
    == 336
)

chronos_empirical_coverage = (
    chronos_covered_count / 336 * 100
)

chronos_interval_summary = pd.DataFrame(
    [{
        "Model": chronos_model_name,
        "Nominal_Coverage_Pct": 80.0,
        "Empirical_Coverage_Pct": (
            chronos_empirical_coverage
        ),
        "Coverage_Gap_pp": (
            chronos_empirical_coverage - 80
        ),
        "Total_Observations": 336,
        "Covered_Observations": chronos_covered_count,
        "Outside_Interval": (
            chronos_below_count
            + chronos_above_count
        ),
        "Below_Lower_Count": chronos_below_count,
        "Above_Upper_Count": chronos_above_count,
        "Below_Lower_Pct": (
            chronos_below_count / 336 * 100
        ),
        "Above_Upper_Pct": (
            chronos_above_count / 336 * 100
        ),
        "Mean_Interval_Width": (
            chronos_interval_results[
                "Interval_Width"
            ].mean()
        ),
        "Median_Interval_Width": (
            chronos_interval_results[
                "Interval_Width"
            ].median()
        ),
        "Minimum_Interval_Width": (
            chronos_interval_results[
                "Interval_Width"
            ].min()
        ),
        "Maximum_Interval_Width": (
            chronos_interval_results[
                "Interval_Width"
            ].max()
        ),
        "Mean_Interval_Score": (
            chronos_interval_results[
                "Interval_Score"
            ].mean()
        ),
        "Negative_Lower_Bounds": int(
            (
                chronos_interval_results[
                    "Lower_80_kW"
                ] < 0
            ).sum()
        ),
        "Quantile_Crossings": 0
    }]
).set_index("Model")

print("\n" + "=" * 70)
print("CHRONOS PREDICTION INTERVAL PERFORMANCE")
print("=" * 70)

display(
    chronos_interval_summary.T.round(4)
)

# 7. Quantile-specific pinball loss

chronos_pinball_records = []

quantile_columns = {
    0.1: "Lower_80_kW",
    0.5: "Forecast",
    0.9: "Upper_80_kW"
}

for quantile, column in quantile_columns.items():

    quantile_error = (
        chronos_interval_results["Actual"]
        - chronos_interval_results[column]
    )

    pinball_loss = np.maximum(
        quantile * quantile_error,
        (quantile - 1) * quantile_error
    )

    chronos_pinball_records.append({
        "Quantile": quantile,
        "Mean_Pinball_Loss": pinball_loss.mean(),
        "Empirical_Quantile_Frequency_Pct": (
            (
                chronos_interval_results["Actual"]
                <= chronos_interval_results[column]
            ).mean() * 100
        ),
        "Nominal_Quantile_Frequency_Pct": (
            quantile * 100
        )
    })

chronos_pinball_results = (
    pd.DataFrame(chronos_pinball_records)
    .set_index("Quantile")
)

print("\nQUANTILE-SPECIFIC PERFORMANCE")

display(
    chronos_pinball_results.round(4)
)

# 8. Forecast-horizon-specific evaluation

chronos_horizon_records = []

for horizon in range(1, 25):

    horizon_data = (
        chronos_interval_results.loc[
            chronos_interval_results["Horizon"]
            == horizon
        ]
    )

    assert len(horizon_data) == 14

    horizon_metrics = evaluate_forecast(
        horizon_data["Actual"],
        horizon_data["Forecast"]
    )

    chronos_horizon_records.append({
        "Horizon": horizon,
        "Observations": len(horizon_data),
        **horizon_metrics,
        "Coverage (%)": (
            horizon_data["Covered"].mean() * 100
        ),
        "Mean_Interval_Width": (
            horizon_data["Interval_Width"].mean()
        ),
        "Mean_Interval_Score": (
            horizon_data["Interval_Score"].mean()
        ),
        "Below_Lower_Count": int(
            horizon_data["Below_Lower"].sum()
        ),
        "Above_Upper_Count": int(
            horizon_data["Above_Upper"].sum()
        )
    })

chronos_horizon_results = (
    pd.DataFrame(chronos_horizon_records)
    .set_index("Horizon")
)

print("\nFORECAST-HORIZON PERFORMANCE")

display(
    chronos_horizon_results.round(4)
)

# 9. Compare horizon RMSE against key operational models

chronos_horizon_reference_models = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "XGBoost_Rolling",
    chronos_model_name
]

horizon_numbers = np.tile(
    np.arange(1, 25),
    14
)

chronos_horizon_comparison_records = []

for horizon in range(1, 25):

    horizon_mask = (
        horizon_numbers == horizon
    )

    record = {"Horizon": horizon}

    for model in chronos_horizon_reference_models:

        actual_values = (
            chronos_test.to_numpy()[horizon_mask]
        )

        predicted_values = (
            forecast_results[model]
            .to_numpy()[horizon_mask]
        )

        record[model] = np.sqrt(
            np.mean(
                (actual_values - predicted_values) ** 2
            )
        )

    chronos_horizon_comparison_records.append(
        record
    )

chronos_horizon_comparison = (
    pd.DataFrame(
        chronos_horizon_comparison_records
    ).set_index("Horizon")
)

print("\nHORIZON RMSE COMPARISON")

display(
    chronos_horizon_comparison.round(4)
)

# 10. Summarise computational efficiency

chronos_computational_summary = pd.DataFrame(
    [{
        "Model": chronos_model_name,
        "Device": "CPU",
        "Context_Length": chronos_selected_context,
        "Pretrained_Parameters": 47718016,
        "Forecast_Origins": 14,
        "Forecast_Observations": 336,
        "Mean_Inference_Seconds": (
            chronos_preliminary_test_summary.loc[
                chronos_model_name,
                "Mean_Inference_Seconds"
            ]
        ),
        "Total_Inference_Seconds": (
            chronos_preliminary_test_summary.loc[
                chronos_model_name,
                "Total_Inference_Seconds"
            ]
        ),
        "Dataset_Specific_Fine_Tuning": False
    }]
).set_index("Model")

print("\nCOMPUTATIONAL EFFICIENCY")

display(
    chronos_computational_summary.T
)

# 11. Save detailed evaluation outputs

chronos_model_comparison.to_csv(
    OUTPUT_DIR / "chronos_model_comparison.csv"
)

chronos_relative_improvement.to_csv(
    OUTPUT_DIR / "chronos_relative_improvement.csv"
)

chronos_family_winners.to_csv(
    OUTPUT_DIR / "chronos_model_family_winners.csv"
)

chronos_interval_summary.to_csv(
    OUTPUT_DIR / "chronos_interval_summary.csv"
)

chronos_interval_results.to_csv(
    OUTPUT_DIR / "chronos_interval_evaluation.csv"
)

chronos_pinball_results.to_csv(
    OUTPUT_DIR / "chronos_pinball_loss.csv"
)

chronos_horizon_results.to_csv(
    OUTPUT_DIR / "chronos_horizon_evaluation.csv"
)

chronos_horizon_comparison.to_csv(
    OUTPUT_DIR / "chronos_horizon_comparison.csv"
)

chronos_computational_summary.to_csv(
    OUTPUT_DIR / "chronos_computational_summary.csv"
)

# 12. Back up consolidated results before updating

consolidated_filenames = [
    "forecast_results.pkl",
    "model_results.pkl",
    "model_comparison.csv",
    "all_model_forecasts.csv"
]

for filename in consolidated_filenames:

    source_path = OUTPUT_DIR / filename

    backup_path = (
        OUTPUT_DIR / f"pre_chronos_{filename}"
    )

    if source_path.exists() and not backup_path.exists():

        shutil.copy2(
            source_path,
            backup_path
        )

# Preserve existing model-result columns

model_results = pd.read_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

previous_model_results = model_results.copy(
    deep=True
)

for metric in metric_columns:

    model_results.loc[
        chronos_model_name, metric
    ] = chronos_test_metrics[metric]

model_results = model_results.sort_values("RMSE")

# Verify previous model-result values are preserved

previous_result_index = (
    previous_model_results.index.drop(
        chronos_model_name,
        errors="ignore"
    )
)

pd.testing.assert_frame_equal(
    previous_model_results.loc[
        previous_result_index
    ],
    model_results.loc[
        previous_result_index,
        previous_model_results.columns
    ],
    check_dtype=False
)

# Update consolidated results

pd.to_pickle(
    forecast_results,
    OUTPUT_DIR / "forecast_results.pkl"
)

pd.to_pickle(
    model_results,
    OUTPUT_DIR / "model_results.pkl"
)

model_results.to_csv(
    OUTPUT_DIR / "model_comparison.csv"
)

forecast_results.to_csv(
    OUTPUT_DIR / "all_model_forecasts.csv"
)

# 13. Figure 1 – Overall model accuracy comparison

plot_comparison = (
    chronos_model_comparison.sort_values(
        "RMSE",
        ascending=False
    )
)

family_colors = {
    "Benchmark": "gray",
    "Statistical": "steelblue",
    "Feature-Based": "darkorange",
    "Foundation": "seagreen"
}

plot_colors = [
    family_colors[family]
    for family in plot_comparison["Model_Family"]
]

fig, ax = plt.subplots(figsize=(13, 9))

bars = ax.barh(
    plot_comparison.index,
    plot_comparison["RMSE"],
    color=plot_colors
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=4,
    fontsize=9
)

ax.set_xlim(
    0,
    plot_comparison["RMSE"].max() * 1.15
)

ax.set_title(
    "Operational Forecasting Models: Test RMSE Comparison",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("RMSE (kW) – Lower Is Better")
ax.set_ylabel("Forecasting Model")

from matplotlib.patches import Patch

legend_handles = [
    Patch(color=color, label=family)
    for family, color in family_colors.items()
]

ax.legend(
    handles=legend_handles,
    loc="lower right"
)

ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_operational_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 14. Figure 2 – Relative improvement

improvement_plot = (
    chronos_relative_improvement.sort_values(
        "RMSE_Improvement_Pct"
    )
)

improvement_colors = [
    "seagreen" if value >= 0 else "indianred"
    for value in improvement_plot[
        "RMSE_Improvement_Pct"
    ]
]

fig, ax = plt.subplots(figsize=(13, 8))

bars = ax.barh(
    improvement_plot.index,
    improvement_plot["RMSE_Improvement_Pct"],
    color=improvement_colors
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4,
    fontsize=9
)

ax.axvline(
    0,
    color="black",
    linewidth=1
)

minimum_value = improvement_plot[
    "RMSE_Improvement_Pct"
].min()

maximum_value = improvement_plot[
    "RMSE_Improvement_Pct"
].max()

ax.set_xlim(
    min(0, minimum_value) - 5,
    max(0, maximum_value) + 8
)

ax.set_title(
    "Chronos RMSE Improvement Relative to Existing Models",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel(
    "RMSE Reduction (%) – Positive Favours Chronos"
)

ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_relative_rmse_improvement.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 15. Figure 3 – Prediction interval diagnostics

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

# Overall interval coverage

coverage_labels = [
    "Below Lower",
    "Inside Interval",
    "Above Upper"
]

coverage_counts = [
    chronos_below_count,
    chronos_covered_count,
    chronos_above_count
]

bars = axes[0, 0].bar(
    coverage_labels,
    coverage_counts,
    color=[
        "indianred",
        "seagreen",
        "darkorange"
    ]
)

axes[0, 0].bar_label(
    bars,
    padding=3
)

axes[0, 0].set_title(
    "Prediction Interval Outcomes"
)

axes[0, 0].set_ylabel(
    "Number of Observations"
)

axes[0, 0].set_ylim(
    0,
    max(coverage_counts) * 1.20
)

# Coverage by forecast horizon

axes[0, 1].bar(
    chronos_horizon_results.index,
    chronos_horizon_results["Coverage (%)"],
    color="steelblue"
)

axes[0, 1].axhline(
    80,
    color="red",
    linestyle="--",
    label="Nominal 80% Coverage"
)

axes[0, 1].set_title(
    "Coverage by Forecast Horizon"
)

axes[0, 1].set_xlabel(
    "Forecast Horizon (Hours)"
)

axes[0, 1].set_ylabel("Coverage (%)")
axes[0, 1].set_ylim(0, 105)
axes[0, 1].legend()

# Interval width by forecast horizon

axes[1, 0].plot(
    chronos_horizon_results.index,
    chronos_horizon_results[
        "Mean_Interval_Width"
    ],
    color="steelblue",
    marker="o",
    markersize=4
)

axes[1, 0].set_title(
    "Mean Prediction Interval Width"
)

axes[1, 0].set_xlabel(
    "Forecast Horizon (Hours)"
)

axes[1, 0].set_ylabel("Interval Width (kW)")

# Interval score by forecast horizon

axes[1, 1].plot(
    chronos_horizon_results.index,
    chronos_horizon_results[
        "Mean_Interval_Score"
    ],
    color="darkorange",
    marker="o",
    markersize=4
)

axes[1, 1].set_title(
    "Mean Interval Score by Forecast Horizon"
)

axes[1, 1].set_xlabel(
    "Forecast Horizon (Hours)"
)

axes[1, 1].set_ylabel(
    "Interval Score – Lower Is Better"
)

for ax in axes.flat:
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)

fig.suptitle(
    "Chronos-Bolt Small: Probabilistic Forecast Evaluation",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_prediction_interval_diagnostics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 16. Figure 4 – Horizon-specific model accuracy

fig, ax = plt.subplots(figsize=(15, 6))

for model in chronos_horizon_reference_models:

    ax.plot(
        chronos_horizon_comparison.index,
        chronos_horizon_comparison[model],
        marker="o",
        markersize=4,
        linewidth=(
            2.8 if model == chronos_model_name
            else 1.5
        ),
        label=model
    )

ax.set_title(
    "Forecast-Horizon RMSE: Chronos and Reference Models",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Forecast Horizon (Hours)")
ax.set_ylabel("RMSE (kW)")
ax.set_xticks(np.arange(1, 25))
ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_horizon_rmse_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 17. Final evaluation summary

chronos_rmse_rank = int(
    chronos_model_comparison.loc[
        chronos_model_name,
        "RMSE_Rank"
    ]
)

chronos_mae_rank = int(
    chronos_model_comparison.loc[
        chronos_model_name,
        "MAE_Rank"
    ]
)

best_operational_model = (
    chronos_model_comparison.index[0]
)

best_operational_rmse = (
    chronos_model_comparison.iloc[0]["RMSE"]
)

print("\n" + "=" * 70)
print("FINAL CHRONOS EVALUATION SUMMARY")
print("=" * 70)

print("Chronos context:", chronos_selected_context)
print("Operational models compared:", len(operational_models))

print("\nACCURACY")

for metric in metric_columns:

    print(
        f"{metric}:",
        round(chronos_test_metrics[metric], 4)
    )

print("Chronos RMSE rank:", chronos_rmse_rank, "/ 16")
print("Chronos MAE rank:", chronos_mae_rank, "/ 16")

print(
    "Chronos MAPE rank:",
    chronos_model_comparison.loc[
        chronos_model_name,
        "MAPE_Rank"
    ],
    "/ 16"
)

print(
    "Chronos sMAPE rank:",
    chronos_model_comparison.loc[
        chronos_model_name,
        "sMAPE_Rank"
    ],
    "/ 16"
)

print("Lowest test RMSE model:", best_operational_model)
print("Lowest test RMSE:", round(best_operational_rmse, 4))

print("\nRELATIVE IMPROVEMENT")

for model in [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "XGBoost_Rolling"
]:

    print(
        f"RMSE improvement versus {model}:",
        round(
            chronos_relative_improvement.loc[
                model,
                "RMSE_Improvement_Pct"
            ],
            4
        ),
        "%"
    )

print("\nPREDICTION INTERVAL PERFORMANCE")

print("Nominal coverage: 80%")

print(
    "Empirical coverage:",
    round(chronos_empirical_coverage, 4),
    "%"
)

print(
    "Coverage gap:",
    round(chronos_empirical_coverage - 80, 4),
    "percentage points"
)

print("Covered observations:", chronos_covered_count)
print("Below lower bound:", chronos_below_count)
print("Above upper bound:", chronos_above_count)

print(
    "Mean interval width:",
    round(
        chronos_interval_results[
            "Interval_Width"
        ].mean(),
        4
    ),
    "kW"
)

print(
    "Mean interval score:",
    round(
        chronos_interval_results[
            "Interval_Score"
        ].mean(),
        4
    )
)

print("\nFORECAST-HORIZON PERFORMANCE")

print(
    "Lowest RMSE horizon:",
    chronos_horizon_results["RMSE"].idxmin()
)

print(
    "Highest RMSE horizon:",
    chronos_horizon_results["RMSE"].idxmax()
)

print(
    "Minimum horizon coverage:",
    round(
        chronos_horizon_results[
            "Coverage (%)"
        ].min(),
        4
    ),
    "%"
)

print(
    "Maximum horizon coverage:",
    round(
        chronos_horizon_results[
            "Coverage (%)"
        ].max(),
        4
    ),
    "%"
)

# 18. Final integrity checks

assert len(chronos_model_comparison) == 16

assert len(chronos_horizon_results) == 24

assert (
    chronos_horizon_results["Observations"]
    == 14
).all()

assert len(chronos_interval_results) == 336

assert chronos_model_name in forecast_results.columns

assert chronos_model_name in model_results.index

assert forecast_results.index.equals(
    chronos_test.index
)

assert not chronos_model_comparison[
    metric_columns
].isna().any().any()

assert (
    chronos_interval_results["Interval_Width"]
    >= 0
).all()

assert (
    chronos_interval_results["Interval_Score"]
    >= 0
).all()

gc.collect()

print("\n" + "=" * 70)
print("FINAL INTEGRITY VERIFICATION")
print("=" * 70)

print("Operational models evaluated: 16")
print("Total aligned model predictions:", 16 * 336)
print("Chronos test observations: 336")
print("Forecast horizons evaluated: 24")
print("Observations per horizon: 14")
print("Quantiles evaluated: 3")
print("Missing accuracy metrics: 0")
print("Quantile crossings: 0")
print("Conditional models included: 0")
print("Previous forecasts preserved: Yes")
print("Previous consolidated results backed up: Yes")
print("Consolidated results updated: Yes")
print("Context selection changed: No")
print("Additional model inference performed: No")
print("Models retrained: 0")
print("Detailed evaluation files saved: 9")
print("Consolidated files updated: 4")
print("Figures saved: 4")

print(
    "\nTotal execution time:",
    round(time.time() - step68_start, 2),
    "seconds"
)

print("\nSTEP 68.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 224 (zero-based) =====
# Step 69.2 – Chronos forecast error diagnostics

import time
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf

step69_start = time.time()

print("=" * 70)
print("CHRONOS FORECAST ERROR DIAGNOSTICS")
print("=" * 70)

# 1. Restore datasets and consolidated forecasts

train_clean = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

forecast_results = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

chronos_test_forecasts = pd.read_pickle(
    OUTPUT_DIR / "chronos_test_forecasts.pkl"
)

chronos_selected_configuration = pd.read_pickle(
    MODEL_DIR / "chronos_selected_configuration.pkl"
)

chronos_model_name = "Chronos_Bolt_Small"

chronos_diagnostic_models = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "SARIMA_AIC_Selected",
    "XGBoost_Lags",
    "XGBoost_Rolling",
    "XGBoost_Historical_Measured",
    chronos_model_name
]

assert all(
    model in forecast_results.columns
    for model in chronos_diagnostic_models
)

assert (
    chronos_selected_configuration[
        "Selected_Context_Length"
    ] == 512
)

chronos_diagnostic_forecasts = forecast_results[
    ["Actual"] + chronos_diagnostic_models
].copy()

assert len(chronos_diagnostic_forecasts) == 336

assert chronos_diagnostic_forecasts.notna().all().all()

assert chronos_diagnostic_forecasts.index.equals(
    chronos_test_forecasts.index
)

assert chronos_diagnostic_forecasts.index.is_unique

assert np.isfinite(
    chronos_diagnostic_forecasts.to_numpy()
).all()

np.testing.assert_allclose(
    chronos_diagnostic_forecasts[chronos_model_name],
    chronos_test_forecasts["Forecast"]
)

np.testing.assert_allclose(
    chronos_diagnostic_forecasts["Actual"],
    chronos_test_forecasts["Actual"]
)

chronos_actual = (
    chronos_diagnostic_forecasts["Actual"]
)

print("\nDIAGNOSTIC CONFIGURATION")

print("Models evaluated:", len(chronos_diagnostic_models))
print("Test observations:", len(chronos_actual))
print("Selected Chronos context: 512 hours")
print("Error definition: Actual minus Forecast")
print("Forecast alignment: Passed")

# 2. Calculate forecasting errors

chronos_forecast_errors = pd.DataFrame(
    index=chronos_actual.index
)

for model in chronos_diagnostic_models:

    chronos_forecast_errors[model] = (
        chronos_actual
        - chronos_diagnostic_forecasts[model]
    )

assert chronos_forecast_errors.shape == (336, 8)

assert chronos_forecast_errors.notna().all().all()

# 3. Error distribution and bias diagnostics

chronos_error_records = []

for model in chronos_diagnostic_models:

    errors = chronos_forecast_errors[model]

    metrics = evaluate_forecast(
        chronos_actual,
        chronos_diagnostic_forecasts[model]
    )

    jb_statistic, jb_pvalue = stats.jarque_bera(
        errors.to_numpy()
    )

    chronos_error_records.append({
        "Model": model,
        "Observations": len(errors),
        **metrics,
        "Mean_Error": errors.mean(),
        "Median_Error": errors.median(),
        "Error_Std": errors.std(ddof=1),
        "Minimum_Error": errors.min(),
        "Maximum_Error": errors.max(),
        "Maximum_Absolute_Error": errors.abs().max(),
        "Skewness": stats.skew(
            errors, bias=False
        ),
        "Excess_Kurtosis": stats.kurtosis(
            errors,
            fisher=True,
            bias=False
        ),
        "Jarque_Bera_Statistic": jb_statistic,
        "Jarque_Bera_P_Value": jb_pvalue,
        "Underprediction_Pct": (
            (errors > 0).mean() * 100
        ),
        "Overprediction_Pct": (
            (errors < 0).mean() * 100
        ),
        "Exact_Prediction_Pct": (
            (errors == 0).mean() * 100
        )
    })

chronos_error_summary = (
    pd.DataFrame(chronos_error_records)
    .set_index("Model")
    .sort_values("RMSE")
)

print("\n" + "=" * 70)
print("FORECAST ERROR DISTRIBUTION AND BIAS")
print("=" * 70)

display(
    chronos_error_summary.round(4)
)

print("\nCHRONOS ERROR DISTRIBUTION")

display(
    chronos_error_summary.loc[
        [chronos_model_name]
    ].T.round(6)
)

# 4. Ljung–Box autocorrelation diagnostics

chronos_ljung_box_records = []

diagnostic_lags = [12, 24, 48]

for model in chronos_diagnostic_models:

    ljung_box = acorr_ljungbox(
        chronos_forecast_errors[model],
        lags=diagnostic_lags,
        model_df=0,
        return_df=True
    )

    for lag, row in ljung_box.iterrows():

        chronos_ljung_box_records.append({
            "Model": model,
            "Lag": int(lag),
            "LB_Statistic": row["lb_stat"],
            "P_Value": row["lb_pvalue"],
            "Reject_No_Autocorrelation_5Pct": (
                row["lb_pvalue"] < 0.05
            )
        })

chronos_error_ljung_box = pd.DataFrame(
    chronos_ljung_box_records
)

print("\n" + "=" * 70)
print("LJUNG–BOX FORECAST ERROR DIAGNOSTICS")
print("=" * 70)

display(
    chronos_error_ljung_box.round(6)
)

# 5. Peak-demand evaluation
# Use the training-only 90th percentile threshold

chronos_peak_threshold = float(
    train_clean.quantile(0.90)
)

chronos_peak_mask = (
    chronos_actual >= chronos_peak_threshold
)

chronos_nonpeak_mask = ~chronos_peak_mask

assert chronos_peak_mask.sum() > 0
assert chronos_nonpeak_mask.sum() > 0

chronos_peak_records = []

for model in chronos_diagnostic_models:

    for demand_group, mask in [
        ("Peak", chronos_peak_mask),
        ("Non-Peak", chronos_nonpeak_mask)
    ]:

        actual_group = chronos_actual.loc[mask]

        forecast_group = (
            chronos_diagnostic_forecasts.loc[
                mask, model
            ]
        )

        group_errors = (
            actual_group - forecast_group
        )

        group_metrics = evaluate_forecast(
            actual_group,
            forecast_group
        )

        relative_underestimation = (
            (
                actual_group.mean()
                - forecast_group.mean()
            )
            / actual_group.mean()
            * 100
        )

        chronos_peak_records.append({
            "Model": model,
            "Demand_Group": demand_group,
            "Observations": len(actual_group),
            **group_metrics,
            "Mean_Actual_kW": actual_group.mean(),
            "Mean_Forecast_kW": forecast_group.mean(),
            "Mean_Error_kW": group_errors.mean(),
            "Relative_Underestimation_Pct": (
                relative_underestimation
            )
        })

chronos_peak_results = pd.DataFrame(
    chronos_peak_records
)

chronos_peak_comparison = (
    chronos_peak_results.loc[
        chronos_peak_results["Demand_Group"] == "Peak"
    ]
    .set_index("Model")
    .sort_values("RMSE")
)

chronos_nonpeak_comparison = (
    chronos_peak_results.loc[
        chronos_peak_results["Demand_Group"]
        == "Non-Peak"
    ]
    .set_index("Model")
    .sort_values("RMSE")
)

print("\n" + "=" * 70)
print("PEAK-DEMAND FORECAST PERFORMANCE")
print("=" * 70)

print(
    "Training-only peak threshold:",
    round(chronos_peak_threshold, 4),
    "kW"
)

print("Peak observations:", int(chronos_peak_mask.sum()))
print("Non-peak observations:", int(chronos_nonpeak_mask.sum()))

print("\nPEAK-DEMAND COMPARISON")

display(
    chronos_peak_comparison.round(4)
)

print("\nNON-PEAK DEMAND COMPARISON")

display(
    chronos_nonpeak_comparison.round(4)
)

# 6. Chronos interval coverage by demand regime

chronos_regime_interval_records = []

for demand_group, mask in [
    ("Peak", chronos_peak_mask),
    ("Non-Peak", chronos_nonpeak_mask)
]:

    regime_data = chronos_test_forecasts.loc[mask]

    below_lower = (
        regime_data["Actual"]
        < regime_data["Lower_80_kW"]
    )

    above_upper = (
        regime_data["Actual"]
        > regime_data["Upper_80_kW"]
    )

    covered = ~below_lower & ~above_upper

    chronos_regime_interval_records.append({
        "Demand_Group": demand_group,
        "Observations": len(regime_data),
        "Coverage_Pct": covered.mean() * 100,
        "Below_Lower_Count": int(below_lower.sum()),
        "Above_Upper_Count": int(above_upper.sum()),
        "Mean_Interval_Width_kW": (
            regime_data["Upper_80_kW"]
            - regime_data["Lower_80_kW"]
        ).mean(),
        "Mean_Interval_Score": (
            regime_data["Interval_Score"].mean()
        )
    })

chronos_regime_interval_results = (
    pd.DataFrame(chronos_regime_interval_records)
    .set_index("Demand_Group")
)

print("\nCHRONOS INTERVAL COVERAGE BY DEMAND REGIME")

display(
    chronos_regime_interval_results.round(4)
)

# 7. Daily forecasting diagnostics

chronos_daily_diagnostic_records = []

for forecast_date, daily_data in (
    chronos_diagnostic_forecasts.groupby(
        chronos_diagnostic_forecasts.index.normalize()
    )
):

    assert len(daily_data) == 24

    for model in chronos_diagnostic_models:

        daily_metrics = evaluate_forecast(
            daily_data["Actual"],
            daily_data[model]
        )

        daily_errors = (
            daily_data["Actual"]
            - daily_data[model]
        )

        chronos_daily_diagnostic_records.append({
            "Date": forecast_date,
            "Model": model,
            "Observations": len(daily_data),
            **daily_metrics,
            "Mean_Error": daily_errors.mean(),
            "Mean_Actual_kW": daily_data["Actual"].mean(),
            "Mean_Forecast_kW": daily_data[model].mean(),
            "Maximum_Absolute_Error": (
                daily_errors.abs().max()
            )
        })

chronos_daily_diagnostics = pd.DataFrame(
    chronos_daily_diagnostic_records
)

chronos_daily_rmse = (
    chronos_daily_diagnostics.pivot(
        index="Date",
        columns="Model",
        values="RMSE"
    )
)

assert chronos_daily_rmse.shape == (14, 8)

chronos_daily_winners = pd.DataFrame({
    "Winning_Model": chronos_daily_rmse.idxmin(axis=1),
    "Lowest_Daily_RMSE": chronos_daily_rmse.min(axis=1)
})

chronos_daily_win_counts = (
    chronos_daily_winners["Winning_Model"]
    .value_counts()
    .reindex(
        chronos_diagnostic_models,
        fill_value=0
    )
    .rename("Daily_Wins")
    .sort_values(ascending=False)
    .to_frame()
)

print("\n" + "=" * 70)
print("DAILY FORECAST PERFORMANCE")
print("=" * 70)

display(
    chronos_daily_rmse.round(4)
)

print("\nDAILY MODEL WINNERS")

display(
    chronos_daily_winners.round(4)
)

print("\nNUMBER OF DAILY RMSE WINS")

display(
    chronos_daily_win_counts
)

# 8. Identify largest Chronos forecasting errors

chronos_selected_error = (
    chronos_forecast_errors[chronos_model_name]
)

chronos_largest_errors = pd.DataFrame({
    "Actual_kW": chronos_actual,
    "Chronos_Forecast_kW": (
        chronos_diagnostic_forecasts[chronos_model_name]
    ),
    "Error_kW": chronos_selected_error,
    "Absolute_Error_kW": chronos_selected_error.abs(),
    "Lower_80_kW": chronos_test_forecasts["Lower_80_kW"],
    "Upper_80_kW": chronos_test_forecasts["Upper_80_kW"],
    "Horizon": chronos_test_forecasts["Horizon"]
})

chronos_largest_errors["Peak_Demand"] = (
    chronos_peak_mask
)

chronos_largest_errors["Interval_Covered"] = (
    (
        chronos_largest_errors["Actual_kW"]
        >= chronos_largest_errors["Lower_80_kW"]
    )
    &
    (
        chronos_largest_errors["Actual_kW"]
        <= chronos_largest_errors["Upper_80_kW"]
    )
)

chronos_largest_errors["Error_Direction"] = np.where(
    chronos_largest_errors["Error_kW"] > 0,
    "Underprediction",
    np.where(
        chronos_largest_errors["Error_kW"] < 0,
        "Overprediction",
        "Exact"
    )
)

chronos_largest_errors = (
    chronos_largest_errors.sort_values(
        "Absolute_Error_kW",
        ascending=False
    ).head(10)
)

print("\n" + "=" * 70)
print("TEN LARGEST CHRONOS FORECAST ERRORS")
print("=" * 70)

display(
    chronos_largest_errors.round(4)
)

# 9. Evaluate maximum observed test demand

chronos_maximum_demand_time = (
    chronos_actual.idxmax()
)

chronos_maximum_demand_comparison = (
    chronos_diagnostic_forecasts.loc[
        chronos_maximum_demand_time,
        chronos_diagnostic_models
    ]
    .rename("Forecast_kW")
    .to_frame()
)

chronos_maximum_demand_comparison["Actual_kW"] = (
    chronos_actual.max()
)

chronos_maximum_demand_comparison["Error_kW"] = (
    chronos_maximum_demand_comparison["Actual_kW"]
    - chronos_maximum_demand_comparison["Forecast_kW"]
)

chronos_maximum_demand_comparison[
    "Absolute_Error_kW"
] = (
    chronos_maximum_demand_comparison["Error_kW"].abs()
)

chronos_maximum_demand_comparison = (
    chronos_maximum_demand_comparison.sort_values(
        "Absolute_Error_kW"
    )
)

print("\nMAXIMUM OBSERVED TEST DEMAND")

print("Timestamp:", chronos_maximum_demand_time)

print(
    "Maximum actual demand:",
    round(chronos_actual.max(), 4),
    "kW"
)

display(
    chronos_maximum_demand_comparison.round(4)
)

# 10. Save diagnostic results

chronos_diagnostic_outputs = {
    "chronos_test_error_summary.csv":
        chronos_error_summary,

    "chronos_test_forecast_errors.csv":
        chronos_forecast_errors,

    "chronos_test_error_ljung_box.csv":
        chronos_error_ljung_box,

    "chronos_peak_demand_results.csv":
        chronos_peak_results,

    "chronos_regime_interval_results.csv":
        chronos_regime_interval_results,

    "chronos_daily_error_diagnostics.csv":
        chronos_daily_diagnostics,

    "chronos_daily_model_winners.csv":
        chronos_daily_winners,

    "chronos_daily_win_counts.csv":
        chronos_daily_win_counts,

    "chronos_largest_test_errors.csv":
        chronos_largest_errors,

    "chronos_maximum_demand_comparison.csv":
        chronos_maximum_demand_comparison
}

for filename, dataframe in (
    chronos_diagnostic_outputs.items()
):

    dataframe.to_csv(
        OUTPUT_DIR / filename,
        index=not isinstance(
            dataframe.index,
            pd.RangeIndex
        )
    )

# 11. Figure 1 – Chronos error diagnostics

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 10)
)

# Error time series

axes[0, 0].plot(
    chronos_selected_error.index,
    chronos_selected_error,
    color="steelblue",
    linewidth=1
)

axes[0, 0].axhline(
    0,
    color="black",
    linestyle="--"
)

axes[0, 0].set_title("Chronos Forecast Errors")
axes[0, 0].set_ylabel("Error (kW)")
axes[0, 0].tick_params(axis="x", rotation=45)

# Error histogram

axes[0, 1].hist(
    chronos_selected_error,
    bins=30,
    density=True,
    color="steelblue",
    alpha=0.70,
    edgecolor="white"
)

error_grid = np.linspace(
    chronos_selected_error.min(),
    chronos_selected_error.max(),
    300
)

axes[0, 1].plot(
    error_grid,
    stats.norm.pdf(
        error_grid,
        loc=chronos_selected_error.mean(),
        scale=chronos_selected_error.std(ddof=1)
    ),
    color="darkorange",
    linewidth=2,
    label="Fitted Normal Distribution"
)

axes[0, 1].set_title("Forecast Error Distribution")
axes[0, 1].set_xlabel("Error (kW)")
axes[0, 1].set_ylabel("Density")
axes[0, 1].legend()

# Normal Q-Q plot

stats.probplot(
    chronos_selected_error,
    dist="norm",
    plot=axes[0, 2]
)

axes[0, 2].set_title("Normal Q–Q Plot")

# Error autocorrelation

plot_acf(
    chronos_selected_error,
    lags=48,
    zero=False,
    ax=axes[1, 0],
    alpha=0.05
)

axes[1, 0].set_title("Forecast Error Autocorrelation")
axes[1, 0].set_xlabel("Lag (Hours)")

# Actual versus forecast

axes[1, 1].scatter(
    chronos_actual,
    chronos_diagnostic_forecasts[chronos_model_name],
    alpha=0.55,
    color="steelblue",
    s=20
)

plot_min = min(
    chronos_actual.min(),
    chronos_diagnostic_forecasts[
        chronos_model_name
    ].min()
)

plot_max = max(
    chronos_actual.max(),
    chronos_diagnostic_forecasts[
        chronos_model_name
    ].max()
)

axes[1, 1].plot(
    [plot_min, plot_max],
    [plot_min, plot_max],
    color="red",
    linestyle="--",
    label="Perfect Forecast"
)

axes[1, 1].set_title("Actual versus Forecast Demand")
axes[1, 1].set_xlabel("Actual Demand (kW)")
axes[1, 1].set_ylabel("Forecast Demand (kW)")
axes[1, 1].legend()

# Forecast error versus actual demand

axes[1, 2].scatter(
    chronos_actual,
    chronos_selected_error,
    alpha=0.55,
    color="darkorange",
    s=20
)

axes[1, 2].axhline(
    0,
    color="black",
    linestyle="--"
)

axes[1, 2].axvline(
    chronos_peak_threshold,
    color="red",
    linestyle=":",
    label="Peak Threshold"
)

axes[1, 2].set_title("Forecast Error versus Actual Demand")
axes[1, 2].set_xlabel("Actual Demand (kW)")
axes[1, 2].set_ylabel("Error (kW)")
axes[1, 2].legend()

for ax in axes.flat:
    ax.grid(alpha=0.20)

fig.suptitle(
    "Chronos-Bolt Small: Test Forecast Error Diagnostics",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_test_error_diagnostics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 12. Figure 2 – Peak and non-peak accuracy

fig, axes = plt.subplots(
    1, 2,
    figsize=(17, 7)
)

for ax, comparison, title in [
    (
        axes[0],
        chronos_peak_comparison,
        "Peak-Demand RMSE"
    ),
    (
        axes[1],
        chronos_nonpeak_comparison,
        "Non-Peak Demand RMSE"
    )
]:

    plot_data = comparison.sort_values(
        "RMSE",
        ascending=False
    )

    colors = [
        "seagreen" if model == chronos_model_name
        else "steelblue"
        for model in plot_data.index
    ]

    bars = ax.barh(
        plot_data.index,
        plot_data["RMSE"],
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3,
        fontsize=9
    )

    ax.set_xlim(
        0,
        plot_data["RMSE"].max() * 1.20
    )

    ax.set_title(title)
    ax.set_xlabel("RMSE (kW)")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

fig.suptitle(
    "Forecast Accuracy by Electricity Demand Regime",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_peak_demand_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 13. Figure 3 – Daily RMSE comparison

fig, ax = plt.subplots(
    figsize=(17, 7)
)

for model in chronos_diagnostic_models:

    ax.plot(
        chronos_daily_rmse.index,
        chronos_daily_rmse[model],
        marker="o",
        markersize=4,
        linewidth=(
            3 if model == chronos_model_name
            else 1.2
        ),
        alpha=(
            1.0 if model == chronos_model_name
            else 0.70
        ),
        label=model
    )

ax.set_title(
    "Daily RMSE: Chronos and Reference Models",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Forecast Date")
ax.set_ylabel("RMSE (kW)")
ax.legend(ncol=2)
ax.grid(alpha=0.25)

fig.autofmt_xdate()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_daily_rmse_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 14. Figure 4 – Error distribution comparison

fig, ax = plt.subplots(
    figsize=(15, 7)
)

boxplot = ax.boxplot(
    [
        chronos_forecast_errors[model].to_numpy()
        for model in chronos_diagnostic_models
    ],
    patch_artist=True,
    showfliers=True
)

for patch, model in zip(
    boxplot["boxes"],
    chronos_diagnostic_models
):

    patch.set_facecolor(
        "seagreen" if model == chronos_model_name
        else "steelblue"
    )

    patch.set_alpha(0.65)

ax.set_xticks(
    np.arange(
        1,
        len(chronos_diagnostic_models) + 1
    )
)

ax.set_xticklabels(
    chronos_diagnostic_models,
    rotation=30,
    ha="right"
)

ax.axhline(
    0,
    color="black",
    linestyle="--"
)

ax.set_title(
    "Test Forecast Error Distribution Across Models",
    fontsize=15,
    fontweight="bold"
)

ax.set_ylabel("Forecast Error (kW)")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_error_distribution_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 15. Final diagnostic summary

chronos_summary = chronos_error_summary.loc[
    chronos_model_name
]

chronos_peak_summary = chronos_peak_comparison.loc[
    chronos_model_name
]

chronos_nonpeak_summary = (
    chronos_nonpeak_comparison.loc[
        chronos_model_name
    ]
)

print("\n" + "=" * 70)
print("FINAL CHRONOS ERROR DIAGNOSTIC SUMMARY")
print("=" * 70)

print("\nOVERALL ERROR PERFORMANCE")

print("MAE:", round(chronos_summary["MAE"], 4))
print("RMSE:", round(chronos_summary["RMSE"], 4))

print(
    "Mean forecast error:",
    round(chronos_summary["Mean_Error"], 4),
    "kW"
)

print(
    "Median forecast error:",
    round(chronos_summary["Median_Error"], 4),
    "kW"
)

print(
    "Error standard deviation:",
    round(chronos_summary["Error_Std"], 4),
    "kW"
)

print(
    "Maximum absolute error:",
    round(chronos_summary["Maximum_Absolute_Error"], 4),
    "kW"
)

print(
    "Underprediction frequency:",
    round(chronos_summary["Underprediction_Pct"], 4),
    "%"
)

print(
    "Overprediction frequency:",
    round(chronos_summary["Overprediction_Pct"], 4),
    "%"
)

print("\nERROR DISTRIBUTION")

print(
    "Skewness:",
    round(chronos_summary["Skewness"], 4)
)

print(
    "Excess kurtosis:",
    round(chronos_summary["Excess_Kurtosis"], 4)
)

print(
    "Jarque–Bera statistic:",
    round(
        chronos_summary["Jarque_Bera_Statistic"],
        4
    )
)

print(
    "Jarque–Bera p-value:",
    f"{chronos_summary['Jarque_Bera_P_Value']:.6e}"
)

print("\nERROR AUTOCORRELATION")

display(
    chronos_error_ljung_box.loc[
        chronos_error_ljung_box["Model"]
        == chronos_model_name
    ].round(6)
)

print("\nPEAK-DEMAND PERFORMANCE")

print(
    "Peak threshold:",
    round(chronos_peak_threshold, 4),
    "kW"
)

print(
    "Chronos peak RMSE:",
    round(chronos_peak_summary["RMSE"], 4)
)

print(
    "Chronos non-peak RMSE:",
    round(chronos_nonpeak_summary["RMSE"], 4)
)

print(
    "Mean peak-demand underestimation:",
    round(
        chronos_peak_summary[
            "Relative_Underestimation_Pct"
        ],
        4
    ),
    "%"
)

print(
    "Best peak-demand model:",
    chronos_peak_comparison.index[0]
)

print(
    "Best non-peak demand model:",
    chronos_nonpeak_comparison.index[0]
)

print(
    "Chronos peak interval coverage:",
    round(
        chronos_regime_interval_results.loc[
            "Peak", "Coverage_Pct"
        ],
        4
    ),
    "%"
)

print(
    "Chronos non-peak interval coverage:",
    round(
        chronos_regime_interval_results.loc[
            "Non-Peak", "Coverage_Pct"
        ],
        4
    ),
    "%"
)

print("\nDAILY FORECAST PERFORMANCE")

print(
    "Chronos daily RMSE wins:",
    int(
        chronos_daily_win_counts.loc[
            chronos_model_name,
            "Daily_Wins"
        ]
    ),
    "/ 14"
)

print(
    "Best Chronos forecast day:",
    chronos_daily_rmse[
        chronos_model_name
    ].idxmin().date()
)

print(
    "Worst Chronos forecast day:",
    chronos_daily_rmse[
        chronos_model_name
    ].idxmax().date()
)

print(
    "Largest Chronos error timestamp:",
    chronos_largest_errors.index[0]
)

# 16. Final integrity checks

assert len(chronos_error_summary) == 8

assert len(chronos_error_ljung_box) == 24

assert len(chronos_peak_results) == 16

assert len(chronos_daily_diagnostics) == 112

assert len(chronos_daily_winners) == 14

assert chronos_daily_win_counts["Daily_Wins"].sum() == 14

assert (
    chronos_peak_mask.sum()
    + chronos_nonpeak_mask.sum()
    == 336
)

assert len(chronos_largest_errors) == 10

assert chronos_forecast_errors.notna().all().all()

gc.collect()

print("\n" + "=" * 70)
print("FINAL INTEGRITY VERIFICATION")
print("=" * 70)

print("Diagnostic models evaluated: 8")
print("Test observations per model: 336")
print("Total forecast errors evaluated: 2688")
print("Missing forecast errors: 0")
print("Ljung–Box tests completed: 24")
print("Demand regimes evaluated: 2")
print("Daily model evaluations: 112")
print("Daily forecast periods: 14")
print("Largest forecast errors identified: 10")
print("Peak threshold derived from training data: Yes")
print("Selected Chronos context changed: No")
print("Additional model inference performed: No")
print("Models retrained: 0")
print("Consolidated forecasts modified: No")

print(
    "Diagnostic files saved:",
    len(chronos_diagnostic_outputs)
)

print("Figures saved: 4")

print(
    "\nTotal execution time:",
    round(time.time() - step69_start, 2),
    "seconds"
)

print("\nSTEP 69.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 227 (zero-based) =====
# Step 70.2 – Chronos next 24-hour future forecasting

import time
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

step70_start = time.time()

print("=" * 70)
print("CHRONOS NEXT 24-HOUR FUTURE FORECASTING")
print("=" * 70)

# 1. Restore historical data and selected configuration

hourly = pd.read_pickle(
    DATA_DIR / "hourly_dataset.pkl"
)

train_clean = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

chronos_test = pd.read_pickle(
    DATA_DIR / "test_dataset.pkl"
)

chronos_selected_configuration = pd.read_pickle(
    MODEL_DIR / "chronos_selected_configuration.pkl"
)

chronos_model_name = "Chronos_Bolt_Small"

chronos_selected_context = int(
    chronos_selected_configuration[
        "Selected_Context_Length"
    ]
)

chronos_future_horizon = 24

assert chronos_selected_context == 512

assert not chronos_selected_configuration[
    "Fine_Tuned"
]

assert not chronos_selected_configuration[
    "Test_Used_For_Selection"
]

# 2. Construct complete available historical series

chronos_additional_history = hourly.loc[
    hourly.index > chronos_test.index.max(),
    "Global_active_power"
].copy()

chronos_complete_history = pd.concat([
    train_clean,
    chronos_test,
    chronos_additional_history
]).sort_index().asfreq("h")

assert chronos_complete_history.index.is_unique

assert len(chronos_complete_history) == 34587

assert len(chronos_additional_history) == 21

assert chronos_complete_history.notna().all()

assert np.isfinite(
    chronos_complete_history.to_numpy()
).all()

# Verify historical observations are preserved

pd.testing.assert_series_equal(
    chronos_complete_history.loc[train_clean.index],
    train_clean,
    check_names=False,
    check_freq=False
)

pd.testing.assert_series_equal(
    chronos_complete_history.loc[chronos_test.index],
    chronos_test,
    check_names=False,
    check_freq=False
)

chronos_latest_timestamp = (
    chronos_complete_history.index.max()
)

assert chronos_latest_timestamp == pd.Timestamp(
    "2010-11-26 20:00:00"
)

chronos_future_index = pd.date_range(
    start=(
        chronos_latest_timestamp
        + pd.Timedelta(hours=1)
    ),
    periods=chronos_future_horizon,
    freq="h"
)

print("\nHISTORICAL DATA VERIFICATION")

print(
    "Original training observations:",
    len(train_clean)
)

print(
    "Previously observed test hours:",
    len(chronos_test)
)

print(
    "Additional observed hours:",
    len(chronos_additional_history)
)

print(
    "Total available historical observations:",
    len(chronos_complete_history)
)

print(
    "Latest available observation:",
    chronos_latest_timestamp
)

print(
    "Missing historical observations:",
    chronos_complete_history.isna().sum()
)

# 3. Prepare the validation-selected context

chronos_future_context = (
    chronos_complete_history
    .iloc[-chronos_selected_context:]
    .copy()
)

assert len(chronos_future_context) == 512

assert chronos_future_context.index.max() == (
    chronos_latest_timestamp
)

assert chronos_future_context.index.equals(
    pd.date_range(
        end=chronos_latest_timestamp,
        periods=chronos_selected_context,
        freq="h"
    )
)

assert (
    chronos_future_context.index.max()
    < chronos_future_index.min()
)

print("\nFORECAST CONFIGURATION")

print("Model:", chronos_model_name)
print("Context length:", chronos_selected_context)
print("Context start:", chronos_future_context.index.min())
print("Context end:", chronos_future_context.index.max())
print("Forecast horizon:", chronos_future_horizon)
print("Forecast start:", chronos_future_index.min())
print("Forecast end:", chronos_future_index.max())
print("Nominal prediction interval coverage: 80%")
print("Future explanatory variables required: No")
print("Context availability check: Passed")

# 4. Generate the next 24-hour forecast

chronos_future_forecast, chronos_future_inference_seconds = (
    generate_chronos_forecast(
        history=chronos_complete_history,
        context_length=chronos_selected_context,
        forecast_horizon=chronos_future_horizon
    )
)

assert len(chronos_future_forecast) == 24

assert chronos_future_forecast.index.equals(
    chronos_future_index
)

assert chronos_future_forecast.notna().all().all()

chronos_future_forecast = (
    chronos_future_forecast.rename(
        columns={
            "Forecast": "Forecast_kW",
            "Interval_Width": "Interval_Width_kW"
        }
    )
)

chronos_future_forecast["Interval_Width_kW"] = (
    chronos_future_forecast["Upper_80_kW"]
    - chronos_future_forecast["Lower_80_kW"]
)

# 5. Verify forecast integrity

chronos_future_numeric_columns = [
    "Forecast_kW",
    "Lower_80_kW",
    "Upper_80_kW",
    "Interval_Width_kW"
]

assert np.isfinite(
    chronos_future_forecast[
        chronos_future_numeric_columns
    ].to_numpy()
).all()

chronos_future_negative_forecasts = int(
    (
        chronos_future_forecast["Forecast_kW"] < 0
    ).sum()
)

chronos_future_negative_lower = int(
    (
        chronos_future_forecast["Lower_80_kW"] < 0
    ).sum()
)

chronos_future_quantile_crossings = int(
    (
        (
            chronos_future_forecast["Lower_80_kW"]
            > chronos_future_forecast["Forecast_kW"]
        )
        |
        (
            chronos_future_forecast["Forecast_kW"]
            > chronos_future_forecast["Upper_80_kW"]
        )
    ).sum()
)

assert chronos_future_quantile_crossings == 0

assert (
    chronos_future_forecast["Interval_Width_kW"] >= 0
).all()

assert chronos_future_forecast.index.min() > (
    chronos_latest_timestamp
)

# Preserve native model outputs without clipping

if chronos_future_negative_forecasts > 0:
    print(
        "WARNING: Negative point forecasts detected."
    )

if chronos_future_negative_lower > 0:
    print(
        "WARNING: Negative lower interval bounds detected."
    )

# 6. Display hourly future forecasts

print("\n" + "=" * 70)
print("CHRONOS NEXT 24-HOUR ELECTRICITY DEMAND FORECAST")
print("=" * 70)

display(
    chronos_future_forecast[
        [
            "Horizon",
            "Forecast_kW",
            "Lower_80_kW",
            "Upper_80_kW",
            "Interval_Width_kW"
        ]
    ].round(4)
)

# 7. Summarise future demand

chronos_future_point = (
    chronos_future_forecast["Forecast_kW"]
)

chronos_future_summary = pd.DataFrame(
    [{
        "Model": chronos_model_name,

        "Context_Length": chronos_selected_context,

        "Context_Start": (
            chronos_future_context.index.min()
        ),

        "Context_End": (
            chronos_future_context.index.max()
        ),

        "Forecast_Origin": chronos_latest_timestamp,

        "Forecast_Start": chronos_future_index.min(),

        "Forecast_End": chronos_future_index.max(),

        "Forecast_Hours": len(chronos_future_forecast),

        "Mean_Demand_kW": chronos_future_point.mean(),

        "Minimum_Demand_kW": chronos_future_point.min(),

        "Minimum_Time": chronos_future_point.idxmin(),

        "Peak_Demand_kW": chronos_future_point.max(),

        "Peak_Time": chronos_future_point.idxmax(),

        "Total_Energy_kWh": chronos_future_point.sum(),

        "Nominal_Interval_Coverage_Pct": 80.0,

        "Mean_Interval_Width_kW": (
            chronos_future_forecast[
                "Interval_Width_kW"
            ].mean()
        ),

        "Minimum_Interval_Width_kW": (
            chronos_future_forecast[
                "Interval_Width_kW"
            ].min()
        ),

        "Maximum_Interval_Width_kW": (
            chronos_future_forecast[
                "Interval_Width_kW"
            ].max()
        ),

        "Negative_Forecasts": (
            chronos_future_negative_forecasts
        ),

        "Negative_Lower_Bounds": (
            chronos_future_negative_lower
        ),

        "Quantile_Crossings": (
            chronos_future_quantile_crossings
        ),

        "Inference_Seconds": (
            chronos_future_inference_seconds
        ),

        "Fine_Tuned": False,

        "Actual_Observations_Available": False

    }]
).set_index("Model")

print("\nFUTURE FORECAST SUMMARY")

display(
    chronos_future_summary.T
)

# 8. Save future forecast outputs

chronos_future_forecast.to_csv(
    OUTPUT_DIR / "chronos_next_24_hours.csv"
)

chronos_future_summary.to_csv(
    OUTPUT_DIR / "chronos_future_summary.csv"
)

chronos_future_forecast.to_pickle(
    OUTPUT_DIR / "chronos_future_forecast.pkl"
)

chronos_future_context.to_pickle(
    OUTPUT_DIR / "chronos_future_context.pkl"
)

# 9. Figure 1 – Recent history and future forecast

chronos_recent_history = (
    chronos_complete_history.iloc[-168:]
)

fig, ax = plt.subplots(
    figsize=(17, 7)
)

ax.plot(
    chronos_recent_history.index,
    chronos_recent_history,
    color="steelblue",
    linewidth=1.3,
    label="Observed Demand – Previous 7 Days"
)

ax.plot(
    chronos_future_forecast.index,
    chronos_future_forecast["Forecast_kW"],
    color="darkorange",
    linewidth=2.5,
    marker="o",
    markersize=3,
    label="Chronos Median Forecast"
)

ax.fill_between(
    chronos_future_forecast.index,
    chronos_future_forecast["Lower_80_kW"],
    chronos_future_forecast["Upper_80_kW"],
    color="darkorange",
    alpha=0.22,
    label="80% Prediction Interval"
)

ax.axvline(
    chronos_latest_timestamp,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label="Forecast Origin"
)

ax.set_title(
    "Chronos-Bolt Small: Next 24-Hour Electricity Demand Forecast",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Date and Time")
ax.set_ylabel("Electricity Demand (kW)")
ax.legend(loc="upper left")
ax.grid(alpha=0.25)

fig.autofmt_xdate()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_next_24_hours.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 10. Figure 2 – Detailed future demand profile

fig, ax = plt.subplots(
    figsize=(15, 7)
)

future_hours = np.arange(1, 25)

ax.plot(
    future_hours,
    chronos_future_forecast["Forecast_kW"],
    color="darkorange",
    marker="o",
    linewidth=2.5,
    label="Median Forecast"
)

ax.fill_between(
    future_hours,
    chronos_future_forecast["Lower_80_kW"],
    chronos_future_forecast["Upper_80_kW"],
    color="darkorange",
    alpha=0.22,
    label="80% Prediction Interval"
)

chronos_future_peak_position = int(
    np.argmax(
        chronos_future_point.to_numpy()
    )
) + 1

chronos_future_min_position = int(
    np.argmin(
        chronos_future_point.to_numpy()
    )
) + 1

ax.scatter(
    chronos_future_peak_position,
    chronos_future_point.max(),
    color="red",
    s=90,
    zorder=5,
    label="Forecast Peak"
)

ax.scatter(
    chronos_future_min_position,
    chronos_future_point.min(),
    color="seagreen",
    s=90,
    zorder=5,
    label="Forecast Minimum"
)

ax.annotate(
    f"Peak: {chronos_future_point.max():.3f} kW",
    (
        chronos_future_peak_position,
        chronos_future_point.max()
    ),
    xytext=(0, 18),
    textcoords="offset points",
    ha="center",
    fontsize=10
)

ax.annotate(
    f"Minimum: {chronos_future_point.min():.3f} kW",
    (
        chronos_future_min_position,
        chronos_future_point.min()
    ),
    xytext=(0, -22),
    textcoords="offset points",
    ha="center",
    fontsize=10
)

ax.set_xticks(future_hours)

ax.set_xticklabels(
    chronos_future_forecast.index.strftime("%H:%M"),
    rotation=45,
    ha="right"
)

ax.set_title(
    "Chronos: Detailed 24-Hour Forecast Demand Profile",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel(
    "Forecast Time – 26 to 27 November 2010"
)

ax.set_ylabel("Electricity Demand (kW)")
ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "chronos_future_demand_profile.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 11. Final future forecast summary

print("\n" + "=" * 70)
print("FINAL CHRONOS FUTURE FORECAST SUMMARY")
print("=" * 70)

print("Model:", chronos_model_name)
print("Context length:", chronos_selected_context)
print("Forecast origin:", chronos_latest_timestamp)
print("Forecast start:", chronos_future_index.min())
print("Forecast end:", chronos_future_index.max())
print("Forecast observations:", len(chronos_future_point))

print("\nEXPECTED DEMAND PROFILE")

print(
    "Mean forecast demand:",
    round(chronos_future_point.mean(), 4),
    "kW"
)

print(
    "Minimum forecast demand:",
    round(chronos_future_point.min(), 4),
    "kW"
)

print(
    "Minimum demand timestamp:",
    chronos_future_point.idxmin()
)

print(
    "Peak forecast demand:",
    round(chronos_future_point.max(), 4),
    "kW"
)

print(
    "Peak demand timestamp:",
    chronos_future_point.idxmax()
)

print(
    "Total forecast energy:",
    round(chronos_future_point.sum(), 4),
    "kWh"
)

print("\nPREDICTION UNCERTAINTY")

print("Nominal prediction interval coverage: 80%")

print(
    "Mean interval width:",
    round(
        chronos_future_forecast[
            "Interval_Width_kW"
        ].mean(),
        4
    ),
    "kW"
)

print(
    "Minimum interval width:",
    round(
        chronos_future_forecast[
            "Interval_Width_kW"
        ].min(),
        4
    ),
    "kW"
)

print(
    "Maximum interval width:",
    round(
        chronos_future_forecast[
            "Interval_Width_kW"
        ].max(),
        4
    ),
    "kW"
)

print(
    "CPU inference time:",
    round(chronos_future_inference_seconds, 4),
    "seconds"
)

# 12. Final integrity verification

assert len(chronos_future_forecast) == 24

assert chronos_future_forecast.index.equals(
    chronos_future_index
)

assert chronos_future_forecast.index.is_unique

assert chronos_future_forecast.notna().all().all()

assert chronos_future_quantile_crossings == 0

assert chronos_future_context.index.max() < (
    chronos_future_forecast.index.min()
)

assert chronos_selected_context == 512

saved_future_files = [
    OUTPUT_DIR / "chronos_next_24_hours.csv",
    OUTPUT_DIR / "chronos_future_summary.csv",
    OUTPUT_DIR / "chronos_future_forecast.pkl",
    OUTPUT_DIR / "chronos_future_context.pkl"
]

saved_future_figures = [
    FIGURE_DIR / "chronos_next_24_hours.png",
    FIGURE_DIR / "chronos_future_demand_profile.png"
]

assert all(
    path.exists() for path in saved_future_files
)

assert all(
    path.exists() for path in saved_future_figures
)

gc.collect()

print("\n" + "=" * 70)
print("FINAL INTEGRITY VERIFICATION")
print("=" * 70)

print(
    "Complete historical observations:",
    len(chronos_complete_history)
)

print(
    "Additional observed hours:",
    len(chronos_additional_history)
)

print(
    "Context observations:",
    len(chronos_future_context)
)

print("Future forecast observations: 24")
print("Missing forecasts: 0")

print(
    "Negative point forecasts:",
    chronos_future_negative_forecasts
)

print(
    "Negative lower bounds:",
    chronos_future_negative_lower
)

print(
    "Quantile crossings:",
    chronos_future_quantile_crossings
)

print("Forecast timestamp alignment: Passed")
print("Future observation leakage: None")
print("Selected context changed: No")
print("Dataset-specific fine-tuning: No")
print("Models retrained: 0")
print("Future explanatory variables used: No")
print("Consolidated test forecasts modified: No")
print("Future actual observations available: No")
print("Future accuracy metrics calculated: No")
print("Forecast files saved:", len(saved_future_files))
print("Figures saved:", len(saved_future_figures))

print(
    "\nTotal execution time:",
    round(time.time() - step70_start, 2),
    "seconds"
)

print("\nSTEP 70.2 COMPLETED SUCCESSFULLY.")
print("=" * 70)

# ===== Notebook cell 230 (zero-based) =====
# Step 71.2 – Consolidated model comparison and integrity verification

import time
import gc
import numpy as np
import pandas as pd

step71_start = time.time()

print("=" * 75)
print("CONSOLIDATED FORECAST RESTORATION AND INTEGRITY VERIFICATION")
print("=" * 75)

# 1. Restore previously saved datasets and results

train_clean = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

test = pd.read_pickle(
    DATA_DIR / "test_dataset.pkl"
)

forecast_results = pd.read_pickle(
    OUTPUT_DIR / "forecast_results.pkl"
)

model_results = pd.read_pickle(
    OUTPUT_DIR / "model_results.pkl"
)

chronos_model_comparison = pd.read_csv(
    OUTPUT_DIR / "chronos_model_comparison.csv",
    index_col=0
)

# 2. Define the operational forecasting models

operational_model_families = {
    "Mean": "Benchmark",
    "Naive": "Benchmark",
    "Seasonal_Naive": "Benchmark",
    "Weekly_Naive": "Benchmark",
    "Drift": "Benchmark",

    "SARIMA": "Statistical",
    "SARIMAX": "Statistical",
    "SARIMA_AIC_Selected": "Statistical",
    "SARIMA_Matched_90Day": "Statistical",
    "SARIMAX_Calendar_90Day": "Statistical",
    "SARIMAX_Historical_90Day": "Statistical",

    "XGBoost_Calendar": "Feature-Based",
    "XGBoost_Lags": "Feature-Based",
    "XGBoost_Rolling": "Feature-Based",
    "XGBoost_Historical_Measured": "Feature-Based",

    "Chronos_Bolt_Small": "Foundation"
}

operational_models = list(
    operational_model_families.keys()
)

assert len(operational_models) == 16

assert len(set(operational_models)) == 16

missing_models = [
    model for model in operational_models
    if model not in forecast_results.columns
]

assert not missing_models, (
    f"Missing operational forecasts: {missing_models}"
)

excluded_forecast_columns = [
    column for column in forecast_results.columns
    if column not in ["Actual"] + operational_models
]

print("\nMODEL INVENTORY")

model_inventory = pd.DataFrame({
    "Model": operational_models,
    "Model_Family": [
        operational_model_families[model]
        for model in operational_models
    ],
    "Operational": True
}).set_index("Model")

display(model_inventory)

print("\nMODEL FAMILY COUNTS")

display(
    model_inventory["Model_Family"]
    .value_counts()
    .rename("Number_of_Models")
    .to_frame()
)

print(
    "\nExcluded forecast columns:",
    excluded_forecast_columns
)

# 3. Restore the common operational forecast dataset

part8_forecasts = forecast_results[
    ["Actual"] + operational_models
].copy()

assert len(part8_forecasts) == 336

assert part8_forecasts.shape == (336, 17)

assert part8_forecasts.index.is_unique

assert part8_forecasts.index.is_monotonic_increasing

assert part8_forecasts.columns.is_unique

assert part8_forecasts.index.equals(test.index)

assert part8_forecasts.notna().all().all()

assert np.isfinite(
    part8_forecasts.to_numpy(dtype=float)
).all()

np.testing.assert_allclose(
    part8_forecasts["Actual"].to_numpy(),
    test.to_numpy(),
    rtol=1e-10,
    atol=1e-10
)

expected_test_index = pd.date_range(
    start="2010-11-12 00:00:00",
    end="2010-11-25 23:00:00",
    freq="h"
)

assert part8_forecasts.index.equals(
    expected_test_index
)

assert train_clean.index.max() < (
    part8_forecasts.index.min()
)

assert len(
    train_clean.index.intersection(
        part8_forecasts.index
    )
) == 0

print("\nCOMMON TEST DATASET VERIFICATION")

print("Training observations:", len(train_clean))
print("Training end:", train_clean.index.max())
print("Test observations:", len(part8_forecasts))
print("Test start:", part8_forecasts.index.min())
print("Test end:", part8_forecasts.index.max())
print("Operational models:", len(operational_models))
print("Actual observation alignment: Passed")
print("Training-test overlap: None")
print("Missing values: 0")
print("Non-finite values: 0")

# 4. Construct common forecast-origin metadata

part8_forecast_metadata = pd.DataFrame(
    index=part8_forecasts.index
)

part8_forecast_metadata["Origin_Number"] = (
    np.repeat(np.arange(1, 15), 24)
)

part8_forecast_metadata["Horizon"] = (
    np.tile(np.arange(1, 25), 14)
)

part8_forecast_metadata["Forecast_Date"] = (
    part8_forecasts.index.normalize()
)

part8_forecast_metadata["Forecast_Origin"] = (
    part8_forecasts.index.normalize()
    - pd.Timedelta(hours=1)
)

assert (
    part8_forecast_metadata
    .groupby("Origin_Number")
    .size()
    .eq(24)
    .all()
)

assert (
    part8_forecast_metadata
    .groupby("Horizon")
    .size()
    .eq(14)
    .all()
)

reconstructed_timestamps = (
    part8_forecast_metadata["Forecast_Origin"]
    + pd.to_timedelta(
        part8_forecast_metadata["Horizon"],
        unit="h"
    )
)

assert np.array_equal(
    reconstructed_timestamps.to_numpy(),
    part8_forecasts.index.to_numpy()
)

print("\nCOMMON FORECAST SCHEDULE")

print("Forecast origins: 14")
print("Forecast horizon: 24 hours")
print("Observations per origin: 24")
print("Observations per horizon: 14")

display(
    part8_forecast_metadata.groupby(
        "Origin_Number"
    ).agg(
        Forecast_Origin=("Forecast_Origin", "first"),
        Forecast_Date=("Forecast_Date", "first"),
        Forecast_Observations=("Horizon", "size"),
        First_Horizon=("Horizon", "min"),
        Last_Horizon=("Horizon", "max")
    )
)

# 5. Independently recalculate all accuracy metrics

part8_actual = part8_forecasts["Actual"].copy()

part8_metric_columns = [
    "MAE",
    "RMSE",
    "MAPE (%)",
    "sMAPE (%)"
]

assert (part8_actual > 0).all()

part8_comparison_records = []

for model in operational_models:

    predicted = part8_forecasts[model].to_numpy(
        dtype=float
    )

    actual = part8_actual.to_numpy(
        dtype=float
    )

    errors = actual - predicted

    absolute_errors = np.abs(errors)

    # Independently calculate the four metrics

    mae = np.mean(absolute_errors)

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    mape = 100 * np.mean(
        absolute_errors / np.abs(actual)
    )

    smape_denominator = (
        np.abs(actual) + np.abs(predicted)
    )

    smape = 200 * np.mean(
        np.divide(
            absolute_errors,
            smape_denominator,
            out=np.zeros_like(absolute_errors),
            where=smape_denominator != 0
        )
    )

    independently_calculated_metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "sMAPE (%)": smape
    }

    # Verify against the existing evaluation function

    existing_function_metrics = evaluate_forecast(
        actual,
        predicted
    )

    np.testing.assert_allclose(
        [
            independently_calculated_metrics[metric]
            for metric in part8_metric_columns
        ],
        [
            existing_function_metrics[metric]
            for metric in part8_metric_columns
        ],
        rtol=1e-10,
        atol=1e-10
    )

    part8_comparison_records.append({
        "Model": model,

        "Model_Family": (
            operational_model_families[model]
        ),

        "Forecast_Observations": len(predicted),

        **independently_calculated_metrics,

        "Mean_Error_kW": np.mean(errors),

        "Negative_Forecasts": int(
            (predicted < 0).sum()
        ),

        "Missing_Forecasts": int(
            np.isnan(predicted).sum()
        ),

        "Operational": True
    })

part8_model_comparison = (
    pd.DataFrame(part8_comparison_records)
    .set_index("Model")
)

# 6. Calculate model rankings

for metric, rank_column in [
    ("RMSE", "RMSE_Rank"),
    ("MAE", "MAE_Rank"),
    ("MAPE (%)", "MAPE_Rank"),
    ("sMAPE (%)", "sMAPE_Rank")
]:

    part8_model_comparison[rank_column] = (
        part8_model_comparison[metric]
        .rank(method="min", ascending=True)
        .astype(int)
    )

part8_model_comparison = (
    part8_model_comparison.sort_values(
        ["RMSE", "MAE"]
    )
)

print("\n" + "=" * 75)
print("CONSOLIDATED OPERATIONAL MODEL ACCURACY")
print("=" * 75)

display(
    part8_model_comparison[
        [
            "Model_Family",
            "Forecast_Observations",
            "MAE",
            "RMSE",
            "MAPE (%)",
            "sMAPE (%)",
            "RMSE_Rank",
            "MAE_Rank",
            "MAPE_Rank",
            "sMAPE_Rank"
        ]
    ].round(4)
)

# 7. Verify against previously saved model comparisons

assert set(
    chronos_model_comparison.index
) == set(operational_models)

part8_metric_verification_records = []

for model in operational_models:

    for metric in part8_metric_columns:

        recalculated_value = float(
            part8_model_comparison.loc[model, metric]
        )

        previous_value = float(
            chronos_model_comparison.loc[model, metric]
        )

        absolute_difference = abs(
            recalculated_value - previous_value
        )

        metrics_match = np.isclose(
            recalculated_value,
            previous_value,
            rtol=1e-7,
            atol=1e-8
        )

        part8_metric_verification_records.append({
            "Model": model,
            "Metric": metric,
            "Recalculated_Value": recalculated_value,
            "Previously_Saved_Value": previous_value,
            "Absolute_Difference": absolute_difference,
            "Verified": bool(metrics_match)
        })

part8_metric_verification = pd.DataFrame(
    part8_metric_verification_records
)

assert part8_metric_verification["Verified"].all(), (
    "Previously saved metric verification failed."
)

print("\nPREVIOUS METRIC VERIFICATION")

print(
    "Accuracy metrics independently recalculated:",
    len(part8_metric_verification)
)

print(
    "Matching previously saved metrics:",
    int(
        part8_metric_verification["Verified"].sum()
    )
)

print(
    "Maximum absolute metric difference:",
    f"{part8_metric_verification['Absolute_Difference'].max():.12e}"
)

# 8. Audit the older consolidated results table

part8_legacy_audit_records = []

for model in operational_models:

    for metric in part8_metric_columns:

        available = (
            model in model_results.index
            and metric in model_results.columns
        )

        recalculated = float(
            part8_model_comparison.loc[model, metric]
        )

        previous = (
            float(model_results.loc[model, metric])
            if available else np.nan
        )

        matches = (
            bool(
                np.isclose(
                    recalculated,
                    previous,
                    rtol=1e-7,
                    atol=1e-8
                )
            )
            if available else False
        )

        part8_legacy_audit_records.append({
            "Model": model,
            "Metric": metric,
            "Available_In_Legacy_Table": available,
            "Recalculated_Value": recalculated,
            "Legacy_Value": previous,
            "Matches": matches
        })

part8_legacy_audit = pd.DataFrame(
    part8_legacy_audit_records
)

part8_legacy_discrepancies = (
    part8_legacy_audit.loc[
        ~part8_legacy_audit["Matches"]
    ]
)

print("\nLEGACY CONSOLIDATED RESULTS AUDIT")

print(
    "Legacy metric entries checked:",
    len(part8_legacy_audit)
)

print(
    "Matching legacy metric entries:",
    int(part8_legacy_audit["Matches"].sum())
)

print(
    "Legacy discrepancies:",
    len(part8_legacy_discrepancies)
)

if not part8_legacy_discrepancies.empty:

    print(
        "NOTE: Legacy discrepancies are reported "
        "without overwriting previous results."
    )

    display(part8_legacy_discrepancies)

# 9. Identify retrospective model family winners

part8_family_winner_records = []

for family in [
    "Benchmark",
    "Statistical",
    "Feature-Based",
    "Foundation"
]:

    family_results = (
        part8_model_comparison.loc[
            part8_model_comparison["Model_Family"]
            == family
        ]
        .sort_values(["RMSE", "MAE"])
    )

    winner = family_results.iloc[0]

    part8_family_winner_records.append({
        "Model_Family": family,
        "Best_Test_Model": family_results.index[0],
        "Models_Evaluated": len(family_results),
        "MAE": winner["MAE"],
        "RMSE": winner["RMSE"],
        "MAPE (%)": winner["MAPE (%)"],
        "sMAPE (%)": winner["sMAPE (%)"]
    })

part8_family_winners = (
    pd.DataFrame(part8_family_winner_records)
    .set_index("Model_Family")
    .sort_values("RMSE")
)

print("\n" + "=" * 75)
print("RETROSPECTIVE TEST-SET MODEL FAMILY WINNERS")
print("=" * 75)

display(
    part8_family_winners.round(4)
)

# 10. Record model selection distinctions

part8_selection_status = pd.DataFrame(
    [
        {
            "Model": "Weekly_Naive",
            "Role": "Strongest benchmark by test RMSE",
            "Selection_Basis": "Retrospective test comparison"
        },
        {
            "Model": "SARIMA",
            "Role": "Original validation-selected SARIMA",
            "Selection_Basis": "Rolling validation RMSE"
        },
        {
            "Model": "SARIMA_AIC_Selected",
            "Role": "Expanded-search AIC-selected SARIMA",
            "Selection_Basis": "Minimum eligible estimation AIC"
        },
        {
            "Model": "XGBoost_Rolling",
            "Role": "Validation-selected operational XGBoost",
            "Selection_Basis": "Rolling validation RMSE"
        },
        {
            "Model": "Chronos_Bolt_Small",
            "Role": "Chronos with selected 512-hour context",
            "Selection_Basis": "Rolling validation RMSE"
        }
    ]
).set_index("Model")

print("\nMODEL SELECTION DISTINCTIONS")

display(part8_selection_status)

# 11. Identify conditional model records

part8_conditional_model_names = [
    model for model in model_results.index
    if "conditional" in str(model).lower()
]

part8_conditional_results = model_results.loc[
    part8_conditional_model_names
].copy()

print("\nCONDITIONAL MODEL INVENTORY")

if not part8_conditional_results.empty:

    display(
        part8_conditional_results.round(4)
    )

else:

    print(
        "No conditional models found in the legacy table."
    )

    print(
        "Previously saved conditional results "
        "remain separate from operational forecasts."
    )

assert not any(
    "conditional" in model.lower()
    for model in operational_models
)

# 12. Construct common forecast error dataset

part8_forecast_errors = pd.DataFrame(
    index=part8_forecasts.index
)

for model in operational_models:

    part8_forecast_errors[model] = (
        part8_actual - part8_forecasts[model]
    )

assert part8_forecast_errors.shape == (336, 16)

assert part8_forecast_errors.notna().all().all()

assert np.isfinite(
    part8_forecast_errors.to_numpy()
).all()

# 13. Create individual model integrity checks

part8_integrity_records = []

for model in operational_models:

    model_forecast = part8_forecasts[model]

    part8_integrity_records.append({
        "Model": model,

        "Forecast_Observations": len(model_forecast),

        "Forecast_Start": model_forecast.index.min(),

        "Forecast_End": model_forecast.index.max(),

        "Missing_Forecasts": int(
            model_forecast.isna().sum()
        ),

        "Non_Finite_Forecasts": int(
            (~np.isfinite(model_forecast)).sum()
        ),

        "Negative_Forecasts": int(
            (model_forecast < 0).sum()
        ),

        "Timestamp_Alignment": (
            model_forecast.index.equals(test.index)
        ),

        "Metrics_Verified": bool(
            part8_metric_verification.loc[
                part8_metric_verification["Model"] == model,
                "Verified"
            ].all()
        ),

        "Conditional_Model": False
    })

part8_integrity_checks = (
    pd.DataFrame(part8_integrity_records)
    .set_index("Model")
)

print("\nINDIVIDUAL MODEL INTEGRITY CHECKS")

display(part8_integrity_checks)

# 14. Save consolidated Part 8 datasets

part8_outputs = {
    "part8_model_inventory.csv":
        model_inventory,

    "part8_operational_model_comparison.csv":
        part8_model_comparison,

    "part8_operational_forecasts.csv":
        part8_forecasts,

    "part8_forecast_metadata.csv":
        part8_forecast_metadata,

    "part8_forecast_errors.csv":
        part8_forecast_errors,

    "part8_metric_verification.csv":
        part8_metric_verification,

    "part8_legacy_results_audit.csv":
        part8_legacy_audit,

    "part8_model_family_winners.csv":
        part8_family_winners,

    "part8_model_selection_status.csv":
        part8_selection_status,

    "part8_model_integrity_checks.csv":
        part8_integrity_checks
}

for filename, dataframe in part8_outputs.items():

    dataframe.to_csv(
        OUTPUT_DIR / filename,
        index=not isinstance(
            dataframe.index,
            pd.RangeIndex
        )
    )

part8_pickle_outputs = {
    "part8_operational_forecasts.pkl":
        part8_forecasts,

    "part8_operational_model_comparison.pkl":
        part8_model_comparison,

    "part8_forecast_metadata.pkl":
        part8_forecast_metadata,

    "part8_forecast_errors.pkl":
        part8_forecast_errors
}

for filename, dataframe in (
    part8_pickle_outputs.items()
):

    dataframe.to_pickle(
        OUTPUT_DIR / filename
    )

# 15. Final integrity verification

assert len(part8_model_comparison) == 16

assert len(part8_metric_verification) == 64

assert part8_metric_verification["Verified"].all()

assert part8_integrity_checks[
    "Timestamp_Alignment"
].all()

assert part8_integrity_checks[
    "Metrics_Verified"
].all()

assert part8_integrity_checks[
    "Missing_Forecasts"
].sum() == 0

assert part8_integrity_checks[
    "Non_Finite_Forecasts"
].sum() == 0

assert part8_forecast_errors.size == 5376

assert len(part8_family_winners) == 4

assert not part8_integrity_checks[
    "Conditional_Model"
].any()

assert all(
    (OUTPUT_DIR / filename).exists()
    for filename in part8_outputs
)

assert all(
    (OUTPUT_DIR / filename).exists()
    for filename in part8_pickle_outputs
)

gc.collect()

print("\n" + "=" * 75)
print("FINAL CONSOLIDATED MODEL COMPARISON SUMMARY")
print("=" * 75)

print("\nBEST MODELS BY ACCURACY METRIC")

for metric in part8_metric_columns:

    best_model = part8_model_comparison[
        metric
    ].idxmin()

    best_value = part8_model_comparison.loc[
        best_model, metric
    ]

    print(
        f"{metric}: {best_model} "
        f"({best_value:.4f})"
    )

print("\nBEST MODEL BY FAMILY")

for family, row in part8_family_winners.iterrows():

    print(
        f"{family}: {row['Best_Test_Model']} "
        f"(RMSE = {row['RMSE']:.4f})"
    )

print("\nFINAL INTEGRITY VERIFICATION")

print("Operational models evaluated: 16")
print("Model families evaluated: 4")
print("Benchmark models: 5")
print("Statistical models: 6")
print("Feature-based models: 4")
print("Foundation models: 1")
print("Common test observations: 336")
print("Common forecast origins: 14")
print("Forecast horizon: 24 hours")
print("Total operational predictions: 5376")
print("Total forecast errors: 5376")
print("Accuracy metrics recalculated: 64")
print("Previously saved metrics verified: 64")

print(
    "Legacy metric discrepancies:",
    len(part8_legacy_discrepancies)
)

print("Missing forecasts: 0")
print("Non-finite forecasts: 0")

print(
    "Negative forecasts:",
    int(
        part8_integrity_checks[
            "Negative_Forecasts"
        ].sum()
    )
)

print("Actual observation alignment: Passed")
print("Forecast timestamp alignment: Passed")
print("Training-test overlap: None")
print("Conditional models in operational ranking: 0")
print("Models retrained: 0")
print("Additional model inference performed: No")
print("Original consolidated forecasts modified: No")
print("Original consolidated results modified: No")

print(
    "CSV files saved:",
    len(part8_outputs)
)

print(
    "Pickle files saved:",
    len(part8_pickle_outputs)
)

print(
    "\nTotal execution time:",
    round(time.time() - step71_start, 2),
    "seconds"
)

print("\nSTEP 71.2 COMPLETED SUCCESSFULLY.")
print("=" * 75)

# ===== Notebook cell 233 (zero-based) =====
# Step 72.2 – Comparative accuracy and benchmark improvement

import time
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

step72_start = time.time()

print("=" * 75)
print("COMPARATIVE ACCURACY AND BENCHMARK IMPROVEMENT")
print("=" * 75)

# 1. Restore verified Part 8 results

part8_model_comparison = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_model_comparison.pkl"
)

part8_forecasts = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_forecasts.pkl"
)

part8_family_winners = pd.read_csv(
    OUTPUT_DIR / "part8_model_family_winners.csv",
    index_col=0
)

part8_metric_columns = [
    "MAE",
    "RMSE",
    "MAPE (%)",
    "sMAPE (%)"
]

assert len(part8_model_comparison) == 16
assert part8_forecasts.shape == (336, 17)

assert part8_model_comparison[
    part8_metric_columns
].notna().all().all()

assert np.isfinite(
    part8_model_comparison[
        part8_metric_columns
    ].to_numpy()
).all()

assert (
    part8_model_comparison[
        part8_metric_columns
    ] > 0
).all().all()

assert part8_model_comparison["Operational"].all()

# 2. Identify the strongest benchmark

part8_benchmark_results = (
    part8_model_comparison.loc[
        part8_model_comparison["Model_Family"]
        == "Benchmark"
    ].sort_values("RMSE")
)

assert len(part8_benchmark_results) == 5

part8_reference_model = (
    part8_benchmark_results["RMSE"].idxmin()
)

assert part8_reference_model == "Weekly_Naive"

part8_reference_metrics = (
    part8_model_comparison.loc[
        part8_reference_model,
        part8_metric_columns
    ].astype(float)
)

print("\nBENCHMARK COMPARISON")

display(
    part8_benchmark_results[
        part8_metric_columns
    ].round(4)
)

print("\nREFERENCE BENCHMARK:", part8_reference_model)

display(
    part8_reference_metrics.to_frame(
        "Reference_Value"
    ).round(4)
)

# 3. Identify the strongest benchmark for each metric

part8_metric_benchmark_records = []

for metric in part8_metric_columns:

    best_benchmark = (
        part8_benchmark_results[metric].idxmin()
    )

    part8_metric_benchmark_records.append({
        "Metric": metric,

        "Best_Benchmark": best_benchmark,

        "Best_Benchmark_Value": (
            part8_benchmark_results.loc[
                best_benchmark, metric
            ]
        ),

        "Weekly_Naive_Value": (
            part8_reference_metrics[metric]
        )
    })

part8_metric_benchmarks = (
    pd.DataFrame(part8_metric_benchmark_records)
    .set_index("Metric")
)

print("\nSTRONGEST BENCHMARK BY METRIC")

display(
    part8_metric_benchmarks.round(4)
)

# 4. Calculate relative improvement against Weekly Naive

part8_benchmark_improvement = (
    part8_model_comparison[
        ["Model_Family"] + part8_metric_columns
    ].copy()
)

part8_improvement_columns = {
    "MAE": "MAE_Improvement_Pct",
    "RMSE": "RMSE_Improvement_Pct",
    "MAPE (%)": "MAPE_Improvement_Pct",
    "sMAPE (%)": "sMAPE_Improvement_Pct"
}

for metric, improvement_column in (
    part8_improvement_columns.items()
):

    reference_value = float(
        part8_reference_metrics[metric]
    )

    part8_benchmark_improvement[
        improvement_column
    ] = (
        (
            reference_value
            - part8_benchmark_improvement[metric]
        )
        / reference_value
        * 100
    )

# Positive improvement means lower forecasting error

part8_benchmark_improvement[
    "RMSE_Skill_Score"
] = (
    1
    - (
        part8_benchmark_improvement["RMSE"]
        / float(part8_reference_metrics["RMSE"])
    ) ** 2
)

part8_benchmark_improvement[
    "Outperforms_Benchmark_RMSE"
] = (
    part8_benchmark_improvement[
        "RMSE_Improvement_Pct"
    ] > 0
)

part8_benchmark_improvement[
    "Outperforms_Benchmark_All_Metrics"
] = (
    part8_benchmark_improvement[
        list(part8_improvement_columns.values())
    ] > 0
).all(axis=1)

part8_benchmark_improvement = (
    part8_benchmark_improvement.sort_values(
        "RMSE_Improvement_Pct",
        ascending=False
    )
)

assert np.allclose(
    part8_benchmark_improvement.loc[
        part8_reference_model,
        list(part8_improvement_columns.values())
    ].astype(float),
    0
)

print("\n" + "=" * 75)
print("RELATIVE IMPROVEMENT AGAINST WEEKLY NAIVE")
print("=" * 75)

display(
    part8_benchmark_improvement[
        [
            "Model_Family",
            "MAE_Improvement_Pct",
            "RMSE_Improvement_Pct",
            "MAPE_Improvement_Pct",
            "sMAPE_Improvement_Pct",
            "RMSE_Skill_Score",
            "Outperforms_Benchmark_All_Metrics"
        ]
    ].round(4)
)

# 5. Improvement against the best benchmark for each metric

part8_metric_specific_improvement = (
    part8_model_comparison[
        ["Model_Family"]
    ].copy()
)

for metric, improvement_column in (
    part8_improvement_columns.items()
):

    best_benchmark_value = float(
        part8_metric_benchmarks.loc[
            metric,
            "Best_Benchmark_Value"
        ]
    )

    part8_metric_specific_improvement[
        improvement_column
    ] = (
        (
            best_benchmark_value
            - part8_model_comparison[metric]
        )
        / best_benchmark_value
        * 100
    )

part8_metric_specific_improvement = (
    part8_metric_specific_improvement.sort_values(
        "RMSE_Improvement_Pct",
        ascending=False
    )
)

print("\nIMPROVEMENT AGAINST METRIC-SPECIFIC BEST BENCHMARKS")

display(
    part8_metric_specific_improvement.round(4)
)

# 6. Calculate overall accuracy rankings

part8_accuracy_ranks = (
    part8_model_comparison[
        ["Model_Family"] + part8_metric_columns
    ].copy()
)

part8_rank_columns = []

for metric, rank_column in [
    ("MAE", "MAE_Rank"),
    ("RMSE", "RMSE_Rank"),
    ("MAPE (%)", "MAPE_Rank"),
    ("sMAPE (%)", "sMAPE_Rank")
]:

    part8_accuracy_ranks[rank_column] = (
        part8_accuracy_ranks[metric]
        .rank(method="min", ascending=True)
        .astype(int)
    )

    part8_rank_columns.append(rank_column)

part8_accuracy_ranks["Mean_Metric_Rank"] = (
    part8_accuracy_ranks[
        part8_rank_columns
    ].mean(axis=1)
)

part8_accuracy_ranks["Overall_Mean_Rank"] = (
    part8_accuracy_ranks["Mean_Metric_Rank"]
    .rank(method="min", ascending=True)
    .astype(int)
)

part8_accuracy_ranks = (
    part8_accuracy_ranks.sort_values(
        ["Mean_Metric_Rank", "RMSE"]
    )
)

print("\n" + "=" * 75)
print("MULTI-METRIC ACCURACY RANKINGS")
print("=" * 75)

display(
    part8_accuracy_ranks[
        ["Model_Family"]
        + part8_rank_columns
        + [
            "Mean_Metric_Rank",
            "Overall_Mean_Rank"
        ]
    ].round(4)
)

# 7. Summarise model-family performance

part8_family_records = []

for family in [
    "Benchmark",
    "Statistical",
    "Feature-Based",
    "Foundation"
]:

    family_data = (
        part8_model_comparison.loc[
            part8_model_comparison["Model_Family"]
            == family
        ]
    )

    family_best_model = (
        family_data["RMSE"].idxmin()
    )

    family_best_rmse = (
        family_data.loc[
            family_best_model,
            "RMSE"
        ]
    )

    part8_family_records.append({
        "Model_Family": family,

        "Models_Evaluated": len(family_data),

        "Best_Test_Model": family_best_model,

        "Best_RMSE": family_best_rmse,

        "Mean_Model_RMSE": (
            family_data["RMSE"].mean()
        ),

        "Median_Model_RMSE": (
            family_data["RMSE"].median()
        ),

        "Worst_RMSE": (
            family_data["RMSE"].max()
        ),

        "Best_RMSE_Improvement_Pct": (
            part8_benchmark_improvement.loc[
                family_best_model,
                "RMSE_Improvement_Pct"
            ]
        ),

        "Models_Better_Than_Weekly_Naive": int(
            (
                family_data["RMSE"]
                < part8_reference_metrics["RMSE"]
            ).sum()
        )
    })

part8_family_accuracy_summary = (
    pd.DataFrame(part8_family_records)
    .set_index("Model_Family")
    .sort_values("Best_RMSE")
)

print("\nMODEL FAMILY ACCURACY SUMMARY")

display(
    part8_family_accuracy_summary.round(4)
)

# 8. Compare selected configurations and retrospective winners

part8_key_comparisons = [
    (
        "SARIMA vs Weekly Naive",
        "SARIMA",
        "Weekly_Naive"
    ),
    (
        "SARIMAX vs Weekly Naive",
        "SARIMAX",
        "Weekly_Naive"
    ),
    (
        "SARIMAX vs SARIMA",
        "SARIMAX",
        "SARIMA"
    ),
    (
        "AIC-selected SARIMA vs Original SARIMA",
        "SARIMA_AIC_Selected",
        "SARIMA"
    ),
    (
        "Matched Calendar SARIMAX vs Matched SARIMA",
        "SARIMAX_Calendar_90Day",
        "SARIMA_Matched_90Day"
    ),
    (
        "Historical SARIMAX vs Matched Calendar SARIMAX",
        "SARIMAX_Historical_90Day",
        "SARIMAX_Calendar_90Day"
    ),
    (
        "XGBoost Lags vs Calendar",
        "XGBoost_Lags",
        "XGBoost_Calendar"
    ),
    (
        "XGBoost Rolling vs Lags",
        "XGBoost_Rolling",
        "XGBoost_Lags"
    ),
    (
        "XGBoost Historical Measured vs Rolling",
        "XGBoost_Historical_Measured",
        "XGBoost_Rolling"
    ),
    (
        "Selected XGBoost vs Weekly Naive",
        "XGBoost_Rolling",
        "Weekly_Naive"
    ),
    (
        "Selected XGBoost vs SARIMAX",
        "XGBoost_Rolling",
        "SARIMAX"
    ),
    (
        "Chronos vs Weekly Naive",
        "Chronos_Bolt_Small",
        "Weekly_Naive"
    ),
    (
        "Chronos vs SARIMA",
        "Chronos_Bolt_Small",
        "SARIMA"
    ),
    (
        "Chronos vs SARIMAX",
        "Chronos_Bolt_Small",
        "SARIMAX"
    ),
    (
        "Chronos vs Best Test XGBoost",
        "Chronos_Bolt_Small",
        "XGBoost_Lags"
    ),
    (
        "Chronos vs Validation-Selected XGBoost",
        "Chronos_Bolt_Small",
        "XGBoost_Rolling"
    )
]

part8_pairwise_records = []

for comparison, candidate, reference in (
    part8_key_comparisons
):

    candidate_metrics = (
        part8_model_comparison.loc[
            candidate,
            part8_metric_columns
        ].astype(float)
    )

    reference_metrics = (
        part8_model_comparison.loc[
            reference,
            part8_metric_columns
        ].astype(float)
    )

    record = {
        "Comparison": comparison,
        "Candidate_Model": candidate,
        "Reference_Model": reference,

        "Candidate_RMSE": candidate_metrics["RMSE"],

        "Reference_RMSE": reference_metrics["RMSE"],

        "Absolute_RMSE_Reduction_kW": (
            reference_metrics["RMSE"]
            - candidate_metrics["RMSE"]
        )
    }

    for metric, improvement_column in (
        part8_improvement_columns.items()
    ):

        record[improvement_column] = (
            (
                reference_metrics[metric]
                - candidate_metrics[metric]
            )
            / reference_metrics[metric]
            * 100
        )

    part8_pairwise_records.append(record)

part8_pairwise_comparison = (
    pd.DataFrame(part8_pairwise_records)
    .set_index("Comparison")
)

print("\n" + "=" * 75)
print("KEY PAIRWISE MODEL COMPARISONS")
print("=" * 75)

display(
    part8_pairwise_comparison[
        [
            "Candidate_RMSE",
            "Reference_RMSE",
            "Absolute_RMSE_Reduction_kW",
            "MAE_Improvement_Pct",
            "RMSE_Improvement_Pct",
            "MAPE_Improvement_Pct",
            "sMAPE_Improvement_Pct"
        ]
    ].round(4)
)

# 9. Identify models outperforming the strongest benchmark

part8_advanced_results = (
    part8_benchmark_improvement.loc[
        part8_benchmark_improvement["Model_Family"]
        != "Benchmark"
    ]
)

part8_advanced_rmse_winners = (
    part8_advanced_results.loc[
        part8_advanced_results[
            "Outperforms_Benchmark_RMSE"
        ]
    ]
)

part8_advanced_all_metric_winners = (
    part8_advanced_results.loc[
        part8_advanced_results[
            "Outperforms_Benchmark_All_Metrics"
        ]
    ]
)

print("\nADVANCED MODEL BENCHMARK PERFORMANCE")

print(
    "Advanced models evaluated:",
    len(part8_advanced_results)
)

print(
    "Advanced models outperforming Weekly Naive in RMSE:",
    len(part8_advanced_rmse_winners)
)

print(
    "Advanced models outperforming Weekly Naive "
    "across all four metrics:",
    len(part8_advanced_all_metric_winners)
)

display(
    part8_advanced_all_metric_winners[
        list(part8_improvement_columns.values())
    ].round(4)
)

# 10. Define consistent plotting labels and colours

part8_family_colours = {
    "Benchmark": "#9CA3AF",
    "Statistical": "#4472C4",
    "Feature-Based": "#ED7D31",
    "Foundation": "#2E8B57"
}

part8_plot_labels = {
    "Mean": "Mean",
    "Naive": "Naive",
    "Seasonal_Naive": "Daily Seasonal Naive",
    "Weekly_Naive": "Weekly Naive",
    "Drift": "Drift",
    "SARIMA": "SARIMA",
    "SARIMAX": "SARIMAX",
    "SARIMA_AIC_Selected": "AIC-Selected SARIMA",
    "SARIMA_Matched_90Day": "Matched SARIMA",
    "SARIMAX_Calendar_90Day": "Matched Calendar SARIMAX",
    "SARIMAX_Historical_90Day": "Historical SARIMAX",
    "XGBoost_Calendar": "XGBoost Calendar",
    "XGBoost_Lags": "XGBoost Lags",
    "XGBoost_Rolling": "XGBoost Rolling",
    "XGBoost_Historical_Measured": "XGBoost Historical",
    "Chronos_Bolt_Small": "Chronos-Bolt Small"
}

from matplotlib.patches import Patch

part8_family_legend = [
    Patch(
        facecolor=colour,
        label=family
    )
    for family, colour in (
        part8_family_colours.items()
    )
]

# 11. Figure 1 – All four accuracy metrics

fig, axes = plt.subplots(
    2, 2,
    figsize=(21, 17)
)

for ax, metric in zip(
    axes.flat,
    part8_metric_columns
):

    plot_data = (
        part8_model_comparison.sort_values(
            metric,
            ascending=False
        )
    )

    colours = [
        part8_family_colours[family]
        for family in plot_data["Model_Family"]
    ]

    bars = ax.barh(
        [
            part8_plot_labels[model]
            for model in plot_data.index
        ],
        plot_data[metric],
        color=colours
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3,
        fontsize=8
    )

    ax.axvline(
        part8_reference_metrics[metric],
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Weekly Naive Reference"
    )

    ax.set_xlim(
        0,
        plot_data[metric].max() * 1.22
    )

    ax.set_title(
        f"Model Comparison: {metric}",
        fontweight="bold"
    )

    ax.set_xlabel(
        f"{metric} (kW)"
        if metric in ["MAE", "RMSE"]
        else metric
    )

    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)

fig.suptitle(
    "Operational Forecast Accuracy Across All 16 Models",
    fontsize=18,
    fontweight="bold"
)

fig.legend(
    handles=part8_family_legend + [
        plt.Line2D(
            [0], [0],
            color="black",
            linestyle="--",
            label="Weekly Naive Reference"
        )
    ],
    loc="lower center",
    ncol=5,
    bbox_to_anchor=(0.5, 0.01)
)

plt.tight_layout(
    rect=[0, 0.04, 1, 0.96]
)

plt.savefig(
    FIGURE_DIR / "part8_all_model_accuracy_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 12. Figure 2 – RMSE improvement against Weekly Naive

plot_data = (
    part8_benchmark_improvement.sort_values(
        "RMSE_Improvement_Pct",
        ascending=True
    )
)

fig, ax = plt.subplots(
    figsize=(15, 10)
)

bars = ax.barh(
    [
        part8_plot_labels[model]
        for model in plot_data.index
    ],
    plot_data["RMSE_Improvement_Pct"],
    color=[
        part8_family_colours[family]
        for family in plot_data["Model_Family"]
    ]
)

ax.bar_label(
    bars,
    labels=[
        f"{value:+.2f}%"
        for value in plot_data["RMSE_Improvement_Pct"]
    ],
    padding=4,
    fontsize=9
)

ax.axvline(
    0,
    color="black",
    linewidth=1.3
)

ax.set_xlim(
    min(
        -5,
        plot_data["RMSE_Improvement_Pct"].min() - 8
    ),
    plot_data["RMSE_Improvement_Pct"].max() + 8
)

ax.set_title(
    "Relative RMSE Improvement Against Weekly Naive",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel(
    "RMSE Reduction (%) – Positive Values Indicate Improvement"
)

ax.legend(
    handles=part8_family_legend,
    loc="lower right"
)

ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "part8_benchmark_rmse_improvement.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 13. Figure 3 – Multi-metric improvement heatmap

from matplotlib.colors import TwoSlopeNorm

heatmap_data = (
    part8_benchmark_improvement[
        list(part8_improvement_columns.values())
    ].copy()
)

heatmap_values = heatmap_data.to_numpy()

heatmap_norm = TwoSlopeNorm(
    vmin=min(-1, heatmap_values.min()),
    vcenter=0,
    vmax=max(1, heatmap_values.max())
)

fig, ax = plt.subplots(
    figsize=(12, 10)
)

image = ax.imshow(
    heatmap_values,
    cmap="RdYlGn",
    norm=heatmap_norm,
    aspect="auto"
)

ax.set_xticks(np.arange(4))

ax.set_xticklabels([
    "MAE",
    "RMSE",
    "MAPE",
    "sMAPE"
])

ax.set_yticks(
    np.arange(len(heatmap_data))
)

ax.set_yticklabels([
    part8_plot_labels[model]
    for model in heatmap_data.index
])

for i in range(heatmap_values.shape[0]):

    for j in range(heatmap_values.shape[1]):

        value = heatmap_values[i, j]

        rgba = image.cmap(
            heatmap_norm(value)
        )

        luminance = (
            0.2126 * rgba[0]
            + 0.7152 * rgba[1]
            + 0.0722 * rgba[2]
        )

        ax.text(
            j,
            i,
            f"{value:+.2f}%",
            ha="center",
            va="center",
            fontsize=9,
            color=(
                "black" if luminance > 0.5
                else "white"
            )
        )

fig.colorbar(
    image,
    ax=ax,
    label="Error Reduction Relative to Weekly Naive (%)"
)

ax.set_title(
    "Multi-Metric Benchmark Improvement",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "part8_metric_improvement_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 14. Figure 4 – Best model from each family

family_plot_data = (
    part8_family_accuracy_summary.sort_values(
        "Best_RMSE",
        ascending=False
    )
)

fig, ax = plt.subplots(
    figsize=(12, 6)
)

family_labels = [
    f"{family}\n"
    f"{part8_plot_labels[row['Best_Test_Model']]}"
    for family, row in family_plot_data.iterrows()
]

bars = ax.barh(
    family_labels,
    family_plot_data["Best_RMSE"],
    color=[
        part8_family_colours[family]
        for family in family_plot_data.index
    ]
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=5,
    fontsize=11
)

ax.set_xlim(
    0,
    family_plot_data["Best_RMSE"].max() * 1.20
)

ax.set_title(
    "Best Retrospective Test Model from Each Family",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Test RMSE (kW)")
ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "part8_best_model_family_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 15. Figure 5 – Comparative accuracy rank heatmap

rank_plot_data = (
    part8_accuracy_ranks[
        part8_rank_columns
    ].copy()
)

fig, ax = plt.subplots(
    figsize=(11, 10)
)

rank_image = ax.imshow(
    rank_plot_data.to_numpy(),
    cmap="RdYlGn_r",
    vmin=1,
    vmax=16,
    aspect="auto"
)

ax.set_xticks(np.arange(4))

ax.set_xticklabels([
    "MAE Rank",
    "RMSE Rank",
    "MAPE Rank",
    "sMAPE Rank"
])

ax.set_yticks(
    np.arange(len(rank_plot_data))
)

ax.set_yticklabels([
    part8_plot_labels[model]
    for model in rank_plot_data.index
])

for i in range(len(rank_plot_data)):

    for j in range(4):

        rank_value = int(
            rank_plot_data.iloc[i, j]
        )

        rgba = rank_image.cmap(
            rank_image.norm(rank_value)
        )

        luminance = (
            0.2126 * rgba[0]
            + 0.7152 * rgba[1]
            + 0.0722 * rgba[2]
        )

        ax.text(
            j,
            i,
            str(rank_value),
            ha="center",
            va="center",
            fontweight="bold",
            color=(
                "black" if luminance > 0.5
                else "white"
            )
        )

fig.colorbar(
    rank_image,
    ax=ax,
    ticks=[1, 4, 8, 12, 16],
    label="Accuracy Rank – Lower Is Better"
)

ax.set_title(
    "Comparative Accuracy Rankings Across Four Metrics",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "part8_accuracy_rank_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# 16. Save comparative accuracy outputs

part8_accuracy_outputs = {
    "part8_metric_specific_benchmarks.csv":
        part8_metric_benchmarks,

    "part8_benchmark_improvement.csv":
        part8_benchmark_improvement,

    "part8_metric_specific_improvement.csv":
        part8_metric_specific_improvement,

    "part8_accuracy_rankings.csv":
        part8_accuracy_ranks,

    "part8_family_accuracy_summary.csv":
        part8_family_accuracy_summary,

    "part8_pairwise_model_comparison.csv":
        part8_pairwise_comparison,

    "part8_advanced_benchmark_winners.csv":
        part8_advanced_rmse_winners,

    "part8_advanced_all_metric_winners.csv":
        part8_advanced_all_metric_winners
}

for filename, dataframe in (
    part8_accuracy_outputs.items()
):

    dataframe.to_csv(
        OUTPUT_DIR / filename
    )

part8_benchmark_improvement.to_pickle(
    OUTPUT_DIR / "part8_benchmark_improvement.pkl"
)

part8_pairwise_comparison.to_pickle(
    OUTPUT_DIR / "part8_pairwise_model_comparison.pkl"
)

# 17. Final comparative accuracy summary

print("\n" + "=" * 75)
print("FINAL COMPARATIVE ACCURACY SUMMARY")
print("=" * 75)

print("\nSTRONGEST BENCHMARK")

print("Reference model:", part8_reference_model)

print(
    "Reference RMSE:",
    round(part8_reference_metrics["RMSE"], 4),
    "kW"
)

print("\nBEST OPERATIONAL MODEL")

part8_best_test_model = (
    part8_model_comparison["RMSE"].idxmin()
)

print("Best test model:", part8_best_test_model)

display(
    part8_model_comparison.loc[
        [part8_best_test_model],
        part8_metric_columns
    ].round(4)
)

print("\nCHRONOS IMPROVEMENT AGAINST WEEKLY NAIVE")

display(
    part8_benchmark_improvement.loc[
        ["Chronos_Bolt_Small"],
        list(part8_improvement_columns.values())
    ].round(4)
)

print("\nCHRONOS RMSE IMPROVEMENT AGAINST KEY MODELS")

chronos_pairwise_results = (
    part8_pairwise_comparison.loc[
        part8_pairwise_comparison["Candidate_Model"]
        == "Chronos_Bolt_Small"
    ]
)

display(
    chronos_pairwise_results[
        [
            "Reference_Model",
            "Reference_RMSE",
            "Candidate_RMSE",
            "Absolute_RMSE_Reduction_kW",
            "RMSE_Improvement_Pct"
        ]
    ].round(4)
)

print("\nFEATURE-BASED MODEL COMPARISON")

display(
    part8_pairwise_comparison.loc[
        [
            "XGBoost Lags vs Calendar",
            "XGBoost Rolling vs Lags",
            "XGBoost Historical Measured vs Rolling"
        ],
        [
            "Candidate_RMSE",
            "Reference_RMSE",
            "RMSE_Improvement_Pct"
        ]
    ].round(4)
)

print("\nSTATISTICAL MODEL COMPARISON")

display(
    part8_pairwise_comparison.loc[
        [
            "SARIMAX vs SARIMA",
            "AIC-selected SARIMA vs Original SARIMA",
            "Matched Calendar SARIMAX vs Matched SARIMA",
            "Historical SARIMAX vs Matched Calendar SARIMAX"
        ],
        [
            "Candidate_RMSE",
            "Reference_RMSE",
            "RMSE_Improvement_Pct"
        ]
    ].round(4)
)

# 18. Final integrity checks

assert len(part8_benchmark_improvement) == 16

assert len(part8_metric_specific_improvement) == 16

assert len(part8_accuracy_ranks) == 16

assert len(part8_family_accuracy_summary) == 4

assert len(part8_pairwise_comparison) == 16

assert len(part8_advanced_results) == 11

assert len(part8_advanced_rmse_winners) == 11

assert part8_best_test_model == "Chronos_Bolt_Small"

assert (
    part8_accuracy_ranks.loc[
        "Chronos_Bolt_Small",
        part8_rank_columns
    ] == 1
).all()

assert np.isfinite(
    part8_benchmark_improvement[
        list(part8_improvement_columns.values())
    ].to_numpy()
).all()

assert all(
    (OUTPUT_DIR / filename).exists()
    for filename in part8_accuracy_outputs
)

part8_accuracy_pickle_files = [
    OUTPUT_DIR / "part8_benchmark_improvement.pkl",
    OUTPUT_DIR / "part8_pairwise_model_comparison.pkl"
]

assert all(
    path.exists()
    for path in part8_accuracy_pickle_files
)

part8_accuracy_figures = [
    "part8_all_model_accuracy_metrics.png",
    "part8_benchmark_rmse_improvement.png",
    "part8_metric_improvement_heatmap.png",
    "part8_best_model_family_comparison.png",
    "part8_accuracy_rank_heatmap.png"
]

assert all(
    (FIGURE_DIR / filename).exists()
    for filename in part8_accuracy_figures
)

gc.collect()

print("\n" + "=" * 75)
print("FINAL INTEGRITY VERIFICATION")
print("=" * 75)

print("Operational models evaluated: 16")
print("Model families evaluated: 4")
print("Accuracy metrics evaluated: 4")
print("Benchmark models evaluated: 5")
print("Advanced models evaluated: 11")
print("Relative metric improvements calculated: 64")
print("Metric-specific improvements calculated: 64")
print("Individual metric ranks calculated: 64")
print("Pairwise model comparisons: 16")

print(
    "Advanced models outperforming benchmark in RMSE:",
    len(part8_advanced_rmse_winners)
)

print(
    "Advanced models outperforming benchmark "
    "across all metrics:",
    len(part8_advanced_all_metric_winners)
)

print("Chronos ranked first across all metrics: Yes")
print("Conditional models included: 0")
print("Missing improvement values: 0")
print("Models retrained: 0")
print("Additional model inference performed: No")
print("Model selection configurations changed: No")
print("Original consolidated results modified: No")
print("Statistical significance established: No")

print(
    "CSV files saved:",
    len(part8_accuracy_outputs)
)

print(
    "Pickle files saved:",
    len(part8_accuracy_pickle_files)
)

print(
    "Figures saved:",
    len(part8_accuracy_figures)
)

print(
    "\nTotal execution time:",
    round(time.time() - step72_start, 2),
    "seconds"
)

print("\nSTEP 72.2 COMPLETED SUCCESSFULLY.")
print("=" * 75)

# ===== Notebook cell 236 (zero-based) =====
# Step 73.2 – Comprehensive comparative forecast visualisation

import time
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

step73_start = time.time()

print("=" * 75)
print("COMPREHENSIVE COMPARATIVE FORECAST VISUALISATION")
print("=" * 75)

# 1. Restore verified forecasting results

part8_forecasts = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_forecasts.pkl"
)

part8_model_comparison = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_model_comparison.pkl"
)

train_clean = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

part8_actual = part8_forecasts["Actual"]

assert part8_forecasts.shape == (336, 17)
assert part8_forecasts.notna().all().all()
assert np.isfinite(part8_forecasts.to_numpy()).all()
assert len(part8_model_comparison) == 16

part8_visual_models = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "XGBoost_Lags",
    "XGBoost_Rolling",
    "Chronos_Bolt_Small"
]

part8_visual_labels = {
    "Mean": "Mean",
    "Naive": "Naive",
    "Seasonal_Naive": "Daily Seasonal Naive",
    "Weekly_Naive": "Weekly Naive",
    "Drift": "Drift",
    "SARIMA": "SARIMA",
    "SARIMAX": "SARIMAX",
    "SARIMA_AIC_Selected": "AIC-Selected SARIMA",
    "SARIMA_Matched_90Day": "Matched SARIMA",
    "SARIMAX_Calendar_90Day": "Matched Calendar SARIMAX",
    "SARIMAX_Historical_90Day": "Historical SARIMAX",
    "XGBoost_Calendar": "XGBoost Calendar",
    "XGBoost_Lags": "XGBoost Lags",
    "XGBoost_Rolling": "XGBoost Rolling",
    "XGBoost_Historical_Measured": "XGBoost Historical",
    "Chronos_Bolt_Small": "Chronos-Bolt Small"
}

part8_visual_colours = {
    "Weekly_Naive": "#808080",
    "SARIMA": "#4472C4",
    "SARIMAX": "#9467BD",
    "XGBoost_Lags": "#ED7D31",
    "XGBoost_Rolling": "#C44E52",
    "Chronos_Bolt_Small": "#2E8B57"
}

part8_visual_figures = []

def save_part8_visual(fig, filename):

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    part8_visual_figures.append(filename)

    plt.show()
    plt.close(fig)


print("\nDATA VERIFICATION")

print("Operational models:", len(part8_model_comparison))
print("Test observations:", len(part8_forecasts))
print("Test start:", part8_forecasts.index.min())
print("Test end:", part8_forecasts.index.max())
print("Missing values: 0")

# 2. Figure 1 – All 16 models grouped by family

families = [
    "Benchmark",
    "Statistical",
    "Feature-Based",
    "Foundation"
]

fig, axes = plt.subplots(
    4, 1,
    figsize=(20, 16),
    sharex=True,
    sharey=True
)

for ax, family in zip(axes, families):

    family_models = part8_model_comparison.index[
        part8_model_comparison["Model_Family"] == family
    ]

    ax.plot(
        part8_actual.index,
        part8_actual,
        color="black",
        linewidth=1.6,
        label="Actual",
        zorder=5
    )

    for model in family_models:

        rmse = part8_model_comparison.loc[
            model, "RMSE"
        ]

        ax.plot(
            part8_forecasts.index,
            part8_forecasts[model],
            linewidth=1.1,
            alpha=0.85,
            label=(
                f"{part8_visual_labels[model]} "
                f"(RMSE={rmse:.4f})"
            )
        )

    ax.set_title(
        f"{family} Models",
        fontweight="bold"
    )

    ax.set_ylabel("Demand (kW)")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.grid(alpha=0.20)

axes[-1].xaxis.set_major_locator(
    mdates.DayLocator(interval=2)
)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%d %b")
)

axes[-1].set_xlabel("Test date")

fig.suptitle(
    "Actual and Forecast Electricity Demand Across All Model Families",
    fontsize=17,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.97])

save_part8_visual(
    fig,
    "part8_all_family_forecasts.png"
)

# 3. Figure 2 – Best retrospective model from each family

family_best_models = [
    part8_model_comparison.loc[
        part8_model_comparison["Model_Family"] == family,
        "RMSE"
    ].idxmin()
    for family in families
]

assert len(family_best_models) == 4

fig, axes = plt.subplots(
    4, 1,
    figsize=(19, 14),
    sharex=True,
    sharey=True
)

for ax, model in zip(axes, family_best_models):

    ax.plot(
        part8_actual.index,
        part8_actual,
        color="black",
        linewidth=1.5,
        label="Actual"
    )

    ax.plot(
        part8_forecasts.index,
        part8_forecasts[model],
        color=part8_visual_colours[model],
        linewidth=1.5,
        label=part8_visual_labels[model]
    )

    rmse = part8_model_comparison.loc[model, "RMSE"]
    mae = part8_model_comparison.loc[model, "MAE"]

    ax.set_title(
        f"{part8_visual_labels[model]} | "
        f"RMSE: {rmse:.4f} kW | MAE: {mae:.4f} kW",
        fontweight="bold"
    )

    ax.set_ylabel("Demand (kW)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.20)

axes[-1].xaxis.set_major_locator(
    mdates.DayLocator(interval=2)
)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%d %b")
)

axes[-1].set_xlabel("Test date")

fig.suptitle(
    "Best Retrospective Test Model from Each Forecasting Family",
    fontsize=17,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.97])

save_part8_visual(
    fig,
    "part8_best_family_forecasts.png"
)

# 4. Select illustrative daily periods
# Selection is based on actual demand, not model errors.

daily_actual_summary = part8_actual.groupby(
    part8_actual.index.normalize()
).agg(["mean", "max", "min"])

daily_actual_summary.columns = [
    "Mean_Actual_kW",
    "Peak_Actual_kW",
    "Minimum_Actual_kW"
]

assert len(daily_actual_summary) == 14

highest_peak_day = (
    daily_actual_summary["Peak_Actual_kW"].idxmax()
)

lowest_demand_day = (
    daily_actual_summary["Mean_Actual_kW"].idxmin()
)

remaining_days = daily_actual_summary.drop(
    index=[highest_peak_day, lowest_demand_day],
    errors="ignore"
)

median_daily_demand = (
    daily_actual_summary["Mean_Actual_kW"].median()
)

typical_demand_day = (
    remaining_days["Mean_Actual_kW"]
    .sub(median_daily_demand)
    .abs()
    .idxmin()
)

selected_daily_periods = {
    "Typical Demand Day": typical_demand_day,
    "Highest Peak Demand Day": highest_peak_day,
    "Lowest Mean Demand Day": lowest_demand_day
}

assert len(set(selected_daily_periods.values())) == 3

print("\nSELECTED DAILY FORECAST PERIODS")

daily_selection_records = []

for description, date in selected_daily_periods.items():

    daily_selection_records.append({
        "Period": description,
        "Date": date,
        "Mean_Actual_kW": daily_actual_summary.loc[
            date, "Mean_Actual_kW"
        ],
        "Peak_Actual_kW": daily_actual_summary.loc[
            date, "Peak_Actual_kW"
        ]
    })

part8_selected_days = pd.DataFrame(
    daily_selection_records
).set_index("Period")

display(part8_selected_days.round(4))

# 5. Figure 3 – Detailed daily forecast comparisons

fig, axes = plt.subplots(
    3, 1,
    figsize=(18, 13),
    sharex=True,
    sharey=True
)

part8_daily_visual_records = []

for ax, (description, date) in zip(
    axes,
    selected_daily_periods.items()
):

    daily_data = part8_forecasts.loc[
        part8_forecasts.index.normalize() == date
    ]

    assert len(daily_data) == 24

    hours = daily_data.index.hour

    ax.plot(
        hours,
        daily_data["Actual"],
        color="black",
        linewidth=2.5,
        marker="o",
        markersize=4,
        label="Actual",
        zorder=10
    )

    for model in part8_visual_models:

        ax.plot(
            hours,
            daily_data[model],
            color=part8_visual_colours[model],
            linewidth=1.5,
            label=part8_visual_labels[model]
        )

        errors = (
            daily_data["Actual"] - daily_data[model]
        )

        part8_daily_visual_records.append({
            "Period": description,
            "Date": date,
            "Model": model,
            "MAE": errors.abs().mean(),
            "RMSE": np.sqrt(np.mean(errors ** 2)),
            "Mean_Error_kW": errors.mean(),
            "Actual_Peak_kW": daily_data["Actual"].max(),
            "Forecast_Peak_kW": daily_data[model].max()
        })

    ax.set_title(
        f"{description} – {date.strftime('%d %B %Y')}",
        fontweight="bold"
    )

    ax.set_ylabel("Demand (kW)")
    ax.grid(alpha=0.25)

axes[0].legend(
    loc="upper right",
    ncol=4,
    fontsize=9
)

axes[-1].set_xticks(range(0, 24, 2))
axes[-1].set_xlabel("Hour of day")

fig.suptitle(
    "Illustrative Daily Electricity Demand Forecasts",
    fontsize=17,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.97])

save_part8_visual(
    fig,
    "part8_selected_daily_forecasts.png"
)

part8_daily_visual_comparison = pd.DataFrame(
    part8_daily_visual_records
)

print("\nSELECTED DAILY PERIOD RMSE")

display(
    part8_daily_visual_comparison.pivot(
        index="Model",
        columns="Period",
        values="RMSE"
    ).round(4)
)

# 6. Calculate average hourly demand profiles

part8_hourly_profiles = (
    part8_forecasts.groupby(
        part8_forecasts.index.hour
    ).mean()
)

part8_hourly_profiles.index.name = "Hour"

assert part8_hourly_profiles.shape == (24, 17)

part8_hourly_profile_errors = (
    part8_hourly_profiles[part8_visual_models]
    .rsub(part8_hourly_profiles["Actual"], axis=0)
)

print("\nAVERAGE HOURLY DEMAND PROFILE")

display(
    part8_hourly_profiles[
        ["Actual"] + part8_visual_models
    ].round(4)
)

# 7. Figure 4 – Average hourly profiles and profile errors

fig, axes = plt.subplots(
    2, 1,
    figsize=(16, 10),
    sharex=True
)

axes[0].plot(
    part8_hourly_profiles.index,
    part8_hourly_profiles["Actual"],
    color="black",
    linewidth=3,
    marker="o",
    markersize=4,
    label="Actual"
)

for model in part8_visual_models:

    axes[0].plot(
        part8_hourly_profiles.index,
        part8_hourly_profiles[model],
        color=part8_visual_colours[model],
        linewidth=1.8,
        label=part8_visual_labels[model]
    )

    axes[1].plot(
        part8_hourly_profile_errors.index,
        part8_hourly_profile_errors[model],
        color=part8_visual_colours[model],
        linewidth=1.6,
        marker="o",
        markersize=3,
        label=part8_visual_labels[model]
    )

axes[0].set_title(
    "Average Hourly Electricity Demand",
    fontweight="bold"
)

axes[0].set_ylabel("Mean demand (kW)")
axes[0].legend(ncol=4, fontsize=9)

axes[1].axhline(
    0,
    color="black",
    linestyle="--"
)

axes[1].set_title(
    "Mean Forecast Error by Hour of Day",
    fontweight="bold"
)

axes[1].set_ylabel("Actual − forecast (kW)")
axes[1].set_xlabel("Hour of day")
axes[1].set_xticks(range(24))

for ax in axes:
    ax.grid(alpha=0.25)

fig.tight_layout()

save_part8_visual(
    fig,
    "part8_average_hourly_demand_profiles.png"
)

# 8. Figure 5 – Actual versus predicted scatter plots

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 12),
    sharex=True,
    sharey=True
)

common_min = min(
    0,
    part8_forecasts[
        ["Actual"] + part8_visual_models
    ].min().min()
)

common_max = (
    part8_forecasts[
        ["Actual"] + part8_visual_models
    ].max().max() * 1.05
)

part8_scatter_records = []

for ax, model in zip(
    axes.flat,
    part8_visual_models
):

    predicted = part8_forecasts[model]

    correlation = part8_actual.corr(predicted)

    mean_error = (
        part8_actual - predicted
    ).mean()

    rmse = part8_model_comparison.loc[
        model, "RMSE"
    ]

    part8_scatter_records.append({
        "Model": model,
        "Pearson_Correlation": correlation,
        "Mean_Error_kW": mean_error,
        "RMSE": rmse
    })

    ax.scatter(
        part8_actual,
        predicted,
        color=part8_visual_colours[model],
        alpha=0.50,
        s=18
    )

    ax.plot(
        [common_min, common_max],
        [common_min, common_max],
        color="black",
        linestyle="--",
        label="Perfect forecast"
    )

    ax.set_xlim(common_min, common_max)
    ax.set_ylim(common_min, common_max)
    ax.set_aspect("equal", adjustable="box")

    ax.set_title(
        f"{part8_visual_labels[model]}\n"
        f"r = {correlation:.3f} | RMSE = {rmse:.4f}",
        fontweight="bold"
    )

    ax.set_xlabel("Actual demand (kW)")
    ax.set_ylabel("Predicted demand (kW)")
    ax.grid(alpha=0.20)

fig.suptitle(
    "Actual Versus Predicted Electricity Demand",
    fontsize=17,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.96])

save_part8_visual(
    fig,
    "part8_actual_vs_predicted_scatter.png"
)

part8_scatter_summary = pd.DataFrame(
    part8_scatter_records
).set_index("Model")

print("\nACTUAL VERSUS PREDICTED SUMMARY")

display(part8_scatter_summary.round(4))

# 9. Identify peak-demand observations
# Threshold is determined exclusively from training data.

part8_peak_threshold = float(
    train_clean.quantile(0.90)
)

part8_peak_mask = (
    part8_actual >= part8_peak_threshold
)

part8_peak_forecasts = part8_forecasts.loc[
    part8_peak_mask
].copy()

assert len(part8_peak_forecasts) == 36

part8_peak_visual_records = []

for model in part8_model_comparison.index:

    peak_actual = part8_peak_forecasts["Actual"]
    peak_predicted = part8_peak_forecasts[model]

    peak_errors = peak_actual - peak_predicted

    part8_peak_visual_records.append({
        "Model": model,
        "Peak_Observations": len(peak_actual),
        "Mean_Actual_kW": peak_actual.mean(),
        "Mean_Forecast_kW": peak_predicted.mean(),
        "Peak_MAE": peak_errors.abs().mean(),
        "Peak_RMSE": np.sqrt(
            np.mean(peak_errors ** 2)
        ),
        "Mean_Error_kW": peak_errors.mean(),
        "Relative_Underestimation_Pct": (
            100 * peak_errors.mean() / peak_actual.mean()
        ),
        "Underpredicted_Peaks_Pct": (
            100 * (peak_errors > 0).mean()
        )
    })

part8_peak_visual_summary = (
    pd.DataFrame(part8_peak_visual_records)
    .set_index("Model")
    .sort_values("Peak_RMSE")
)

print("\nPEAK-DEMAND FORECAST COMPARISON")

print(
    "Training-derived peak threshold:",
    round(part8_peak_threshold, 4),
    "kW"
)

print("Peak observations:", len(part8_peak_forecasts))

print(
    "Non-peak observations:",
    len(part8_forecasts) - len(part8_peak_forecasts)
)

display(part8_peak_visual_summary.round(4))

# 10. Figure 6 – Peak-demand forecasting performance

fig, axes = plt.subplots(
    2, 1,
    figsize=(18, 13)
)

peak_plot_positions = np.arange(
    len(part8_peak_forecasts)
)

axes[0].plot(
    peak_plot_positions,
    part8_peak_forecasts["Actual"],
    color="black",
    linewidth=2.5,
    marker="o",
    label="Actual"
)

for model in part8_visual_models:

    axes[0].plot(
        peak_plot_positions,
        part8_peak_forecasts[model],
        color=part8_visual_colours[model],
        linewidth=1.4,
        marker=".",
        label=part8_visual_labels[model]
    )

axes[0].axhline(
    part8_peak_threshold,
    color="black",
    linestyle=":",
    label="Training peak threshold"
)

axes[0].set_title(
    "Forecasts During Observed Peak-Demand Hours",
    fontweight="bold"
)

axes[0].set_xlabel(
    "Peak observation number (non-contiguous hours)"
)

axes[0].set_ylabel("Demand (kW)")
axes[0].legend(ncol=4, fontsize=9)
axes[0].grid(alpha=0.20)

peak_plot_data = (
    part8_peak_visual_summary.sort_values(
        "Peak_RMSE",
        ascending=False
    )
)

family_colours = {
    "Benchmark": "#9CA3AF",
    "Statistical": "#4472C4",
    "Feature-Based": "#ED7D31",
    "Foundation": "#2E8B57"
}

bars = axes[1].barh(
    [
        part8_visual_labels[model]
        for model in peak_plot_data.index
    ],
    peak_plot_data["Peak_RMSE"],
    color=[
        family_colours[
            part8_model_comparison.loc[
                model, "Model_Family"
            ]
        ]
        for model in peak_plot_data.index
    ]
)

axes[1].bar_label(
    bars,
    fmt="%.4f",
    padding=4,
    fontsize=9
)

axes[1].set_xlim(
    0,
    peak_plot_data["Peak_RMSE"].max() * 1.20
)

axes[1].set_title(
    "Peak-Demand RMSE Across All 16 Operational Models",
    fontweight="bold"
)

axes[1].set_xlabel("Peak RMSE (kW)")
axes[1].grid(axis="x", alpha=0.25)
axes[1].set_axisbelow(True)

fig.tight_layout()

save_part8_visual(
    fig,
    "part8_peak_demand_forecast_comparison.png"
)

# 11. Compare maximum observed demand

part8_maximum_demand_time = part8_actual.idxmax()

part8_maximum_demand = float(
    part8_actual.max()
)

part8_maximum_demand_comparison = (
    part8_forecasts.loc[
        part8_maximum_demand_time,
        part8_model_comparison.index
    ].rename("Forecast_kW").to_frame()
)

part8_maximum_demand_comparison[
    "Actual_kW"
] = part8_maximum_demand

part8_maximum_demand_comparison[
    "Underestimation_kW"
] = (
    part8_maximum_demand
    - part8_maximum_demand_comparison["Forecast_kW"]
)

part8_maximum_demand_comparison[
    "Absolute_Error_kW"
] = (
    part8_maximum_demand_comparison[
        "Underestimation_kW"
    ].abs()
)

part8_maximum_demand_comparison = (
    part8_maximum_demand_comparison.sort_values(
        "Absolute_Error_kW"
    )
)

print("\nMAXIMUM OBSERVED DEMAND COMPARISON")

print("Timestamp:", part8_maximum_demand_time)

print(
    "Maximum actual demand:",
    round(part8_maximum_demand, 4),
    "kW"
)

display(
    part8_maximum_demand_comparison.round(4)
)

# 12. Save numerical outputs

part8_visual_outputs = {
    "part8_selected_visualisation_days.csv":
        part8_selected_days,

    "part8_selected_daily_forecast_comparison.csv":
        part8_daily_visual_comparison,

    "part8_average_hourly_profiles.csv":
        part8_hourly_profiles,

    "part8_hourly_profile_errors.csv":
        part8_hourly_profile_errors,

    "part8_actual_predicted_summary.csv":
        part8_scatter_summary,

    "part8_peak_visual_summary.csv":
        part8_peak_visual_summary,

    "part8_maximum_demand_comparison.csv":
        part8_maximum_demand_comparison
}

for filename, dataframe in part8_visual_outputs.items():

    dataframe.to_csv(
        OUTPUT_DIR / filename,
        index=not isinstance(
            dataframe.index,
            pd.RangeIndex
        )
    )

# 13. Final integrity checks

assert len(part8_visual_figures) == 6
assert len(part8_visual_outputs) == 7
assert len(part8_peak_visual_summary) == 16
assert len(part8_daily_visual_comparison) == 18
assert len(part8_scatter_summary) == 6
assert len(part8_selected_days) == 3

assert all(
    (FIGURE_DIR / filename).exists()
    for filename in part8_visual_figures
)

assert all(
    (OUTPUT_DIR / filename).exists()
    for filename in part8_visual_outputs
)

assert part8_peak_visual_summary.notna().all().all()

gc.collect()

print("\n" + "=" * 75)
print("FINAL COMPARATIVE VISUALISATION SUMMARY")
print("=" * 75)

print("\nBEST MODEL FROM EACH FAMILY")

for model in family_best_models:

    print(
        f"{part8_visual_labels[model]}: "
        f"RMSE = "
        f"{part8_model_comparison.loc[model, 'RMSE']:.4f}"
    )

print("\nBEST PEAK-DEMAND MODEL")

best_peak_model = (
    part8_peak_visual_summary["Peak_RMSE"].idxmin()
)

print("Model:", best_peak_model)

print(
    "Peak RMSE:",
    round(
        part8_peak_visual_summary.loc[
            best_peak_model, "Peak_RMSE"
        ],
        4
    )
)

print("\nCHRONOS PEAK-DEMAND PERFORMANCE")

display(
    part8_peak_visual_summary.loc[
        ["Chronos_Bolt_Small"]
    ].round(4)
)

print("\nFINAL INTEGRITY VERIFICATION")

print("Operational models visualised: 16")
print("Model families visualised: 4")
print("Common test observations: 336")
print("Detailed comparison models: 6")
print("Selected illustrative days: 3")
print("Daily model comparisons: 18")
print("Hourly demand profile hours: 24")
print("Peak-demand observations: 36")
print("Non-peak observations: 300")
print("Peak threshold derived from training data: Yes")
print("Daily periods selected using model errors: No")
print("Conditional models included: 0")
print("Models retrained: 0")
print("Additional model inference performed: No")
print("Original forecasts modified: No")
print("Model selection changed: No")

print("CSV files saved:", len(part8_visual_outputs))
print("Figures saved:", len(part8_visual_figures))

print(
    "\nTotal execution time:",
    round(time.time() - step73_start, 2),
    "seconds"
)

print("\nSTEP 73.2 COMPLETED SUCCESSFULLY.")
print("=" * 75)

# ===== Notebook cell 239 (zero-based) =====
# ============================================================
# STEP 74.2: COMPARATIVE ERROR DIAGNOSTICS AND STATISTICAL
# SIGNIFICANCE ANALYSIS
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import skew, kurtosis, jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
from statsmodels.stats.multitest import multipletests
from IPython.display import display

step74_start = time.perf_counter()

# ------------------------------------------------------------
# 1. Load existing operational forecasts
# ------------------------------------------------------------

# Use the shared project directories
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

part8_forecasts = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_forecasts.pkl"
)

part8_model_comparison = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_model_comparison.pkl"
)

part8_forecast_metadata = pd.read_pickle(
    OUTPUT_DIR / "part8_forecast_metadata.pkl"
)

models74 = [
    c for c in part8_forecasts.columns
    if c != "Actual"
]

actual74 = part8_forecasts["Actual"].astype(float)

errors74 = part8_forecasts[models74].rsub(
    actual74, axis=0
)

assert len(models74) == 16
assert len(actual74) == 336
assert part8_forecasts.index.is_unique
assert part8_forecasts.index.is_monotonic_increasing
assert part8_forecasts.index.equals(
    part8_forecast_metadata.index
)
assert np.isfinite(part8_forecasts.to_numpy()).all()

assert (
    part8_forecasts.index.to_series()
    .diff().dropna() == pd.Timedelta(hours=1)
).all()

assert (
    part8_forecasts.index.normalize()
    .value_counts() == 24
).all()

assert not any(
    "conditional" in m.lower() for m in models74
)

original_forecasts74 = part8_forecasts.copy(deep=True)

print("=" * 75)
print("COMPARATIVE ERROR DIAGNOSTICS")
print("=" * 75)

print("Operational models:", len(models74))
print("Test observations:", len(actual74))
print("Forecast origins:", len(actual74) // 24)
print("Missing values:", errors74.isna().sum().sum())
print("Error definition: Actual - Forecast")


# ------------------------------------------------------------
# 2. Error distribution and bias diagnostics
# ------------------------------------------------------------

diagnostic_rows74 = []
ljung_rows74 = []

for model in models74:

    e = errors74[model].to_numpy()
    jb = jarque_bera(e)

    diagnostic_rows74.append({
        "Model": model,
        "Model_Family": part8_model_comparison.loc[
            model, "Model_Family"
        ],
        "Observations": len(e),
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "Mean_Error_kW": np.mean(e),
        "Median_Error_kW": np.median(e),
        "Error_Std_kW": np.std(e, ddof=1),
        "Minimum_Error_kW": np.min(e),
        "Maximum_Error_kW": np.max(e),
        "Maximum_Absolute_Error_kW": np.max(np.abs(e)),
        "Skewness": skew(e, bias=False),
        "Excess_Kurtosis": kurtosis(e, bias=False),
        "Underprediction_Pct": 100 * np.mean(e > 0),
        "Overprediction_Pct": 100 * np.mean(e < 0),
        "Exact_Prediction_Pct": 100 * np.mean(e == 0),
        "Jarque_Bera_Statistic": jb.statistic,
        "Jarque_Bera_P_Value": jb.pvalue
    })

    lb = acorr_ljungbox(
        e,
        lags=[12, 24, 48],
        return_df=True
    )

    for lag, row in lb.iterrows():

        ljung_rows74.append({
            "Model": model,
            "Lag": lag,
            "LB_Statistic": row["lb_stat"],
            "P_Value": row["lb_pvalue"],
            "Reject_No_Autocorrelation_5Pct":
                row["lb_pvalue"] < 0.05
        })

part8_error_diagnostics = (
    pd.DataFrame(diagnostic_rows74)
    .set_index("Model")
    .sort_values("RMSE")
)

part8_ljung_box = pd.DataFrame(ljung_rows74)

print("\nERROR DISTRIBUTION SUMMARY")

display(
    part8_error_diagnostics[
        [
            "MAE", "RMSE", "Mean_Error_kW",
            "Error_Std_kW", "Skewness",
            "Excess_Kurtosis",
            "Underprediction_Pct",
            "Overprediction_Pct"
        ]
    ].round(4)
)

print("\nLJUNG-BOX AUTOCORRELATION TESTS")

display(
    part8_ljung_box.pivot(
        index="Model",
        columns="Lag",
        values="P_Value"
    ).reindex(
        part8_error_diagnostics.index
    ).style.format("{:.3e}")
)


# ------------------------------------------------------------
# 3. Daily forecasting consistency
# ------------------------------------------------------------

daily_rows74 = []

for date, group in errors74.groupby(
    errors74.index.normalize()
):

    for model in models74:

        e = group[model].to_numpy()

        daily_rows74.append({
            "Date": date,
            "Model": model,
            "Observations": len(e),
            "MAE": np.mean(np.abs(e)),
            "RMSE": np.sqrt(np.mean(e ** 2)),
            "Mean_Error_kW": np.mean(e)
        })

part8_daily_errors = pd.DataFrame(daily_rows74)

part8_daily_rmse = part8_daily_errors.pivot(
    index="Date",
    columns="Model",
    values="RMSE"
)

part8_daily_mae = part8_daily_errors.pivot(
    index="Date",
    columns="Model",
    values="MAE"
)

part8_daily_winners = pd.DataFrame({
    "Best_RMSE_Model": part8_daily_rmse.idxmin(axis=1),
    "Best_RMSE": part8_daily_rmse.min(axis=1),
    "Best_MAE_Model": part8_daily_mae.idxmin(axis=1),
    "Best_MAE": part8_daily_mae.min(axis=1)
})

part8_daily_consistency = pd.DataFrame({
    "Mean_Daily_RMSE": part8_daily_rmse.mean(),
    "Median_Daily_RMSE": part8_daily_rmse.median(),
    "Std_Daily_RMSE": part8_daily_rmse.std(),
    "Best_Daily_RMSE": part8_daily_rmse.min(),
    "Worst_Daily_RMSE": part8_daily_rmse.max(),
    "RMSE_Daily_Wins":
        part8_daily_winners["Best_RMSE_Model"]
        .value_counts().reindex(models74, fill_value=0),
    "MAE_Daily_Wins":
        part8_daily_winners["Best_MAE_Model"]
        .value_counts().reindex(models74, fill_value=0)
}).sort_values("Mean_Daily_RMSE")

print("\nDAILY FORECAST WINNERS")
display(part8_daily_winners.round(4))

print("\nDAILY PERFORMANCE CONSISTENCY")
display(part8_daily_consistency.round(4))


# ------------------------------------------------------------
# 4. Forecast horizon diagnostics
# ------------------------------------------------------------

horizon_rows74 = []

horizons74 = part8_forecast_metadata["Horizon"]

assert set(horizons74.unique()) == set(range(1, 25))
assert (horizons74.value_counts() == 14).all()

for horizon in range(1, 25):

    mask = horizons74 == horizon

    for model in models74:

        e = errors74.loc[mask, model].to_numpy()

        horizon_rows74.append({
            "Horizon": horizon,
            "Model": model,
            "Observations": len(e),
            "MAE": np.mean(np.abs(e)),
            "RMSE": np.sqrt(np.mean(e ** 2)),
            "Mean_Error_kW": np.mean(e)
        })

part8_horizon_errors = pd.DataFrame(horizon_rows74)

part8_horizon_rmse = part8_horizon_errors.pivot(
    index="Horizon",
    columns="Model",
    values="RMSE"
)

part8_horizon_mae = part8_horizon_errors.pivot(
    index="Horizon",
    columns="Model",
    values="MAE"
)

part8_horizon_summary = pd.DataFrame({
    "Best_Horizon": part8_horizon_rmse.idxmin(),
    "Best_Horizon_RMSE": part8_horizon_rmse.min(),
    "Worst_Horizon": part8_horizon_rmse.idxmax(),
    "Worst_Horizon_RMSE": part8_horizon_rmse.max()
}).reindex(part8_error_diagnostics.index)

print("\nFORECAST HORIZON SUMMARY")
display(part8_horizon_summary.round(4))


# ------------------------------------------------------------
# 5. Paired circular moving-block bootstrap
# ------------------------------------------------------------

# Positive loss differences indicate that the candidate
# outperforms the reference.
#
# Primary analysis: 48-hour blocks.
# Sensitivity analysis: 24-hour and 72-hour blocks.
#
# Blocks begin at daily forecast origins and preserve
# consecutive hours within each sampled block.

BOOTSTRAP_REPLICATIONS = 10000
BOOTSTRAP_SEED = 42
BLOCK_LENGTHS_DAYS = [1, 2, 3]
PRIMARY_BLOCK_DAYS = 2

rng74 = np.random.default_rng(BOOTSTRAP_SEED)

n_days74 = len(actual74) // 24

comparison_pairs74 = [
    (model, "Weekly_Naive")
    for model in models74
    if model != "Weekly_Naive"
]

comparison_pairs74 += [
    ("Chronos_Bolt_Small", "SARIMA"),
    ("Chronos_Bolt_Small", "SARIMAX"),
    ("Chronos_Bolt_Small", "XGBoost_Lags"),
    ("Chronos_Bolt_Small", "XGBoost_Rolling"),
    ("Chronos_Bolt_Small", "XGBoost_Historical_Measured"),
    ("SARIMAX", "SARIMA"),
    ("XGBoost_Rolling", "SARIMA"),
    ("XGBoost_Lags", "XGBoost_Rolling")
]

assert len(comparison_pairs74) == len(
    set(comparison_pairs74)
)

# Aggregate losses within each 24-hour forecast origin.

daily_absolute_losses74 = np.abs(
    errors74.to_numpy()
).reshape(n_days74, 24, len(models74)).mean(axis=1)

daily_squared_losses74 = (
    errors74.to_numpy() ** 2
).reshape(n_days74, 24, len(models74)).mean(axis=1)

model_positions74 = {
    model: i for i, model in enumerate(models74)
}

bootstrap_rows74 = []

for block_days in BLOCK_LENGTHS_DAYS:

    n_blocks = int(np.ceil(n_days74 / block_days))

    starts = rng74.integers(
        0,
        n_days74,
        size=(BOOTSTRAP_REPLICATIONS, n_blocks)
    )

    sampled_days = (
        starts[:, :, None]
        + np.arange(block_days)[None, None, :]
    ) % n_days74

    sampled_days = sampled_days.reshape(
        BOOTSTRAP_REPLICATIONS, -1
    )[:, :n_days74]

    # Identical sampled days are used for every model.

    boot_mae = daily_absolute_losses74[
        sampled_days
    ].mean(axis=1)

    boot_mse = daily_squared_losses74[
        sampled_days
    ].mean(axis=1)

    boot_rmse = np.sqrt(boot_mse)

    for candidate, reference in comparison_pairs74:

        ci = model_positions74[candidate]
        ri = model_positions74[reference]

        loss_settings = [
            (
                "Absolute_Error",
                daily_absolute_losses74,
                boot_mae
            ),
            (
                "Squared_Error",
                daily_squared_losses74,
                boot_mse
            )
        ]

        for loss_name, daily_loss, boot_loss in loss_settings:

            observed_difference = np.mean(
                daily_loss[:, ri] - daily_loss[:, ci]
            )

            bootstrap_difference = (
                boot_loss[:, ri] - boot_loss[:, ci]
            )

            lower, upper = np.quantile(
                bootstrap_difference,
                [0.025, 0.975]
            )

            # Approximate two-sided null-centred
            # bootstrap p-value.

            centred_difference = (
                bootstrap_difference - observed_difference
            )

            p_value = (
                1 + np.sum(
                    np.abs(centred_difference)
                    >= np.abs(observed_difference)
                )
            ) / (BOOTSTRAP_REPLICATIONS + 1)

            bootstrap_rmse_difference = (
                boot_rmse[:, ri] - boot_rmse[:, ci]
            )

            rmse_lower, rmse_upper = np.quantile(
                bootstrap_rmse_difference,
                [0.025, 0.975]
            )

            reference_rmse = np.sqrt(
                daily_squared_losses74[:, ri].mean()
            )

            candidate_rmse = np.sqrt(
                daily_squared_losses74[:, ci].mean()
            )

            bootstrap_rows74.append({
                "Candidate": candidate,
                "Reference": reference,
                "Loss": loss_name,
                "Block_Days": block_days,
                "Block_Hours": block_days * 24,
                "Replications": BOOTSTRAP_REPLICATIONS,
                "Observed_Loss_Difference":
                    observed_difference,
                "CI_95_Lower": lower,
                "CI_95_Upper": upper,
                "Bootstrap_P_Value": p_value,
                "CI_Excludes_Zero":
                    bool(lower > 0 or upper < 0),
                "RMSE_Reduction_kW":
                    reference_rmse - candidate_rmse,
                "RMSE_Reduction_Pct":
                    100 * (
                        reference_rmse - candidate_rmse
                    ) / reference_rmse,
                "RMSE_Difference_CI_Lower": rmse_lower,
                "RMSE_Difference_CI_Upper": rmse_upper
            })

part8_bootstrap_results = pd.DataFrame(
    bootstrap_rows74
)

# Holm adjustment across all model-pair and loss
# comparisons within each block-length analysis.

part8_bootstrap_results["Holm_Adjusted_P_Value"] = np.nan

for block_days, group in part8_bootstrap_results.groupby(
    "Block_Days"
):

    adjusted = multipletests(
        group["Bootstrap_P_Value"].to_numpy(),
        alpha=0.05,
        method="holm"
    )[1]

    part8_bootstrap_results.loc[
        group.index, "Holm_Adjusted_P_Value"
    ] = adjusted

part8_bootstrap_results["Significant_After_Holm"] = (
    part8_bootstrap_results["Holm_Adjusted_P_Value"] < 0.05
)

part8_bootstrap_results["Interpretation"] = np.select(
    [
        (
            part8_bootstrap_results["Significant_After_Holm"]
            & (
                part8_bootstrap_results[
                    "Observed_Loss_Difference"
                ] > 0
            )
        ),
        (
            part8_bootstrap_results["Significant_After_Holm"]
            & (
                part8_bootstrap_results[
                    "Observed_Loss_Difference"
                ] < 0
            )
        )
    ],
    [
        "Evidence favouring candidate",
        "Evidence favouring reference"
    ],
    default="Insufficient adjusted statistical evidence"
)

part8_bootstrap_primary = part8_bootstrap_results.loc[
    part8_bootstrap_results["Block_Days"]
    == PRIMARY_BLOCK_DAYS
].copy()

part8_bootstrap_sensitivity = (
    part8_bootstrap_results.groupby(
        ["Candidate", "Reference", "Loss"]
    ).agg(
        Block_Lengths_Evaluated=("Block_Days", "count"),
        Significant_Block_Lengths=(
            "Significant_After_Holm", "sum"
        ),
        CI_Excludes_Zero_Count=("CI_Excludes_Zero", "sum"),
        Minimum_Adjusted_P_Value=(
            "Holm_Adjusted_P_Value", "min"
        ),
        Maximum_Adjusted_P_Value=(
            "Holm_Adjusted_P_Value", "max"
        )
    ).reset_index()
)

print("\n" + "=" * 75)
print("PRIMARY BOOTSTRAP RESULTS: 48-HOUR BLOCKS")
print("=" * 75)

bootstrap_display_columns74 = [
    "Candidate",
    "Reference",
    "Observed_Loss_Difference",
    "CI_95_Lower",
    "CI_95_Upper",
    "Bootstrap_P_Value",
    "Holm_Adjusted_P_Value",
    "Significant_After_Holm"
]

print("\nSQUARED-ERROR LOSS COMPARISONS")

display(
    part8_bootstrap_primary.loc[
        part8_bootstrap_primary["Loss"] == "Squared_Error",
        bootstrap_display_columns74
    ].round(6)
)

print("\nABSOLUTE-ERROR LOSS COMPARISONS")

display(
    part8_bootstrap_primary.loc[
        part8_bootstrap_primary["Loss"] == "Absolute_Error",
        bootstrap_display_columns74
    ].round(6)
)

print("\nCHRONOS BLOCK-LENGTH SENSITIVITY")

display(
    part8_bootstrap_results.loc[
        (
            part8_bootstrap_results["Candidate"]
            == "Chronos_Bolt_Small"
        )
        & (
            part8_bootstrap_results["Loss"]
            == "Squared_Error"
        ),
        [
            "Reference",
            "Block_Hours",
            "RMSE_Reduction_Pct",
            "RMSE_Difference_CI_Lower",
            "RMSE_Difference_CI_Upper",
            "Bootstrap_P_Value",
            "Holm_Adjusted_P_Value",
            "Significant_After_Holm"
        ]
    ].round(6)
)


# ------------------------------------------------------------
# 6. Visualisation settings
# ------------------------------------------------------------

family_colors74 = {
    "Benchmark": "#9CA3AF",
    "Statistical": "#4169B1",
    "Feature-Based": "#ED8936",
    "Foundation": "#2E8B57"
}

labels74 = {
    "Mean": "Mean",
    "Naive": "Naive",
    "Seasonal_Naive": "Daily Seasonal Naive",
    "Weekly_Naive": "Weekly Naive",
    "Drift": "Drift",
    "SARIMA": "SARIMA",
    "SARIMAX": "SARIMAX",
    "SARIMA_AIC_Selected": "AIC-Selected SARIMA",
    "SARIMA_Matched_90Day": "Matched SARIMA",
    "SARIMAX_Calendar_90Day": "Matched Calendar SARIMAX",
    "SARIMAX_Historical_90Day": "Historical SARIMAX",
    "XGBoost_Calendar": "XGBoost Calendar",
    "XGBoost_Lags": "XGBoost Lags",
    "XGBoost_Rolling": "XGBoost Rolling",
    "XGBoost_Historical_Measured": "XGBoost Historical",
    "Chronos_Bolt_Small": "Chronos-Bolt Small"
}

selected_models74 = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "XGBoost_Lags",
    "XGBoost_Rolling",
    "Chronos_Bolt_Small"
]

selected_colors74 = {
    "Weekly_Naive": "#808080",
    "SARIMA": "#4169B1",
    "SARIMAX": "#9467BD",
    "XGBoost_Lags": "#ED8936",
    "XGBoost_Rolling": "#C44E52",
    "Chronos_Bolt_Small": "#2E8B57"
}

saved_figures74 = []

def save_figure74(fig, filename):

    path = FIGURE_DIR / filename

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    saved_figures74.append(path)
    plt.show()
    plt.close(fig)


# ------------------------------------------------------------
# 7. Figure 1: Error distributions and systematic bias
# ------------------------------------------------------------

ordered_models74 = part8_error_diagnostics.index.tolist()

fig, axes = plt.subplots(
    1, 2, figsize=(18, 9)
)

box = axes[0].boxplot(
    [
        errors74[m].to_numpy()
        for m in ordered_models74
    ],
    vert=False,
    patch_artist=True,
    showfliers=True
)

for patch, model in zip(
    box["boxes"], ordered_models74
):

    family = part8_model_comparison.loc[
        model, "Model_Family"
    ]

    patch.set_facecolor(
        family_colors74.get(family, "#999999")
    )

    patch.set_alpha(0.75)

axes[0].set_yticks(
    range(1, len(ordered_models74) + 1)
)

axes[0].set_yticklabels(
    [labels74[m] for m in ordered_models74]
)

axes[0].invert_yaxis()
axes[0].axvline(0, color="black", linestyle="--")
axes[0].set_xlabel("Actual - Forecast (kW)")
axes[0].set_title("Forecast Error Distributions")
axes[0].grid(axis="x", alpha=0.2)

bias_values = part8_error_diagnostics.loc[
    ordered_models74, "Mean_Error_kW"
]

axes[1].barh(
    [labels74[m] for m in ordered_models74],
    bias_values,
    color=[
        family_colors74.get(
            part8_model_comparison.loc[m, "Model_Family"],
            "#999999"
        )
        for m in ordered_models74
    ]
)

axes[1].invert_yaxis()
axes[1].axvline(0, color="black", linestyle="--")
axes[1].set_xlabel("Mean Error (kW)")
axes[1].set_title("Systematic Forecast Bias")
axes[1].grid(axis="x", alpha=0.2)

fig.suptitle(
    "Comparative Error Distributions and Bias",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()

save_figure74(
    fig,
    "part8_comparative_error_distributions.png"
)


# ------------------------------------------------------------
# 8. Figure 2: Error autocorrelation
# ------------------------------------------------------------

fig, axes = plt.subplots(
    3, 2, figsize=(15, 10),
    sharex=True
)

for ax, model in zip(
    axes.ravel(), selected_models74
):

    acf_values = acf(
        errors74[model],
        nlags=48,
        fft=True
    )

    ax.stem(
        np.arange(1, 49),
        acf_values[1:],
        basefmt=" "
    )

    approximate_bound = 1.96 / np.sqrt(len(actual74))

    ax.axhline(
        approximate_bound,
        color="grey",
        linestyle="--"
    )

    ax.axhline(
        -approximate_bound,
        color="grey",
        linestyle="--"
    )

    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_title(labels74[model])
    ax.set_ylabel("Autocorrelation")
    ax.set_xlabel("Lag (hours)")
    ax.grid(alpha=0.15)

fig.suptitle(
    "Forecast Error Autocorrelation\n"
    "Dashed lines: approximate white-noise reference bounds",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout()

save_figure74(
    fig,
    "part8_comparative_error_autocorrelation.png"
)


# ------------------------------------------------------------
# 9. Figure 3: Daily forecasting consistency
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 1, figsize=(15, 10)
)

for model in selected_models74:

    axes[0].plot(
        part8_daily_rmse.index,
        part8_daily_rmse[model],
        marker="o",
        label=labels74[model],
        color=selected_colors74[model]
    )

axes[0].set_title("Daily RMSE Across Selected Models")
axes[0].set_ylabel("RMSE (kW)")
axes[0].legend(ncol=3)
axes[0].grid(alpha=0.2)

daily_wins = part8_daily_consistency[
    "RMSE_Daily_Wins"
].sort_values(ascending=True)

axes[1].barh(
    [labels74[m] for m in daily_wins.index],
    daily_wins.values,
    color=[
        family_colors74.get(
            part8_model_comparison.loc[m, "Model_Family"],
            "#999999"
        )
        for m in daily_wins.index
    ]
)

axes[1].set_title(
    "Daily RMSE Wins Across All 16 Operational Models"
)

axes[1].set_xlabel("Number of Test Days")
axes[1].grid(axis="x", alpha=0.2)

fig.tight_layout()

save_figure74(
    fig,
    "part8_daily_forecast_consistency.png"
)


# ------------------------------------------------------------
# 10. Figure 4: Horizon-dependent forecasting accuracy
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 1, figsize=(14, 9),
    sharex=True
)

for model in selected_models74:

    axes[0].plot(
        part8_horizon_rmse.index,
        part8_horizon_rmse[model],
        marker="o",
        label=labels74[model],
        color=selected_colors74[model]
    )

    axes[1].plot(
        part8_horizon_mae.index,
        part8_horizon_mae[model],
        marker="o",
        label=labels74[model],
        color=selected_colors74[model]
    )

axes[0].set_title("RMSE by Forecast Horizon")
axes[0].set_ylabel("RMSE (kW)")
axes[0].legend(ncol=3)

axes[1].set_title("MAE by Forecast Horizon")
axes[1].set_ylabel("MAE (kW)")
axes[1].set_xlabel("Forecast Horizon (hours)")
axes[1].set_xticks(range(1, 25))

for ax in axes:
    ax.grid(alpha=0.2)

fig.suptitle(
    "Horizon-Dependent Forecast Accuracy",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()

save_figure74(
    fig,
    "part8_comparative_horizon_accuracy.png"
)


# ------------------------------------------------------------
# 11. Figure 5: Bootstrap confidence intervals
# ------------------------------------------------------------

forest74 = part8_bootstrap_primary.loc[
    (
        part8_bootstrap_primary["Candidate"]
        == "Chronos_Bolt_Small"
    )
    & (
        part8_bootstrap_primary["Loss"]
        == "Squared_Error"
    )
].copy()

forest74 = forest74.sort_values(
    "RMSE_Reduction_kW"
)

fig, ax = plt.subplots(figsize=(12, 6))

for i, (_, row) in enumerate(forest74.iterrows()):

    point = row["RMSE_Reduction_kW"]
    lower = row["RMSE_Difference_CI_Lower"]
    upper = row["RMSE_Difference_CI_Upper"]

    ax.hlines(
        i, lower, upper,
        color="#4169B1",
        linewidth=2
    )

    ax.plot(
        point, i,
        marker="o",
        color="#2E8B57",
        markersize=7
    )

ax.set_yticks(range(len(forest74)))

ax.set_yticklabels(
    [
        "Chronos vs " + labels74[m]
        for m in forest74["Reference"]
    ]
)

ax.axvline(
    0, color="black",
    linestyle="--"
)

ax.set_xlabel(
    "Reference RMSE - Chronos RMSE (kW)"
)

ax.set_title(
    "Chronos Relative Accuracy: Paired Bootstrap\n"
    "95% Pointwise Confidence Intervals | 48-Hour Blocks",
    fontweight="bold"
)

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

save_figure74(
    fig,
    "part8_chronos_bootstrap_confidence_intervals.png"
)


# ------------------------------------------------------------
# 12. Figure 6: Block-length sensitivity
# ------------------------------------------------------------

sensitivity_plot74 = part8_bootstrap_results.loc[
    (
        part8_bootstrap_results["Candidate"]
        == "Chronos_Bolt_Small"
    )
    & (
        part8_bootstrap_results["Loss"]
        == "Squared_Error"
    )
]

references74 = sensitivity_plot74[
    "Reference"
].unique().tolist()

fig, ax = plt.subplots(figsize=(13, 7))

offsets74 = {
    1: -0.22,
    2: 0,
    3: 0.22
}

block_colors74 = {
    1: "#4169B1",
    2: "#2E8B57",
    3: "#ED8936"
}

for block_days in BLOCK_LENGTHS_DAYS:

    subset = sensitivity_plot74.loc[
        sensitivity_plot74["Block_Days"] == block_days
    ].set_index("Reference").reindex(references74)

    positions = (
        np.arange(len(references74))
        + offsets74[block_days]
    )

    ax.barh(
        positions,
        subset["Holm_Adjusted_P_Value"],
        height=0.20,
        label=f"{block_days * 24}-hour blocks",
        color=block_colors74[block_days]
    )

ax.axvline(
    0.05,
    color="black",
    linestyle="--",
    label="5% significance threshold"
)

ax.set_yticks(range(len(references74)))

ax.set_yticklabels(
    [labels74[m] for m in references74]
)

ax.set_xlim(0, 1.05)
ax.set_xlabel("Holm-Adjusted Bootstrap P-Value")

ax.set_title(
    "Sensitivity of Chronos Statistical Comparisons\n"
    "Across Alternative Bootstrap Block Lengths",
    fontweight="bold"
)

ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

save_figure74(
    fig,
    "part8_bootstrap_block_length_sensitivity.png"
)


# ------------------------------------------------------------
# 13. Save all diagnostic outputs
# ------------------------------------------------------------

outputs74 = {
    "part8_error_diagnostics.csv":
        part8_error_diagnostics,
    "part8_error_ljung_box.csv":
        part8_ljung_box,
    "part8_daily_error_diagnostics.csv":
        part8_daily_errors,
    "part8_daily_rmse.csv":
        part8_daily_rmse,
    "part8_daily_mae.csv":
        part8_daily_mae,
    "part8_daily_model_winners.csv":
        part8_daily_winners,
    "part8_daily_consistency.csv":
        part8_daily_consistency,
    "part8_horizon_error_diagnostics.csv":
        part8_horizon_errors,
    "part8_horizon_summary.csv":
        part8_horizon_summary,
    "part8_bootstrap_all_results.csv":
        part8_bootstrap_results,
    "part8_bootstrap_primary_results.csv":
        part8_bootstrap_primary,
    "part8_bootstrap_sensitivity.csv":
        part8_bootstrap_sensitivity
}

for filename, dataframe in outputs74.items():

    dataframe.to_csv(
        OUTPUT_DIR / filename,
        index=not isinstance(
            dataframe.index, pd.RangeIndex
        )
    )


# ------------------------------------------------------------
# 14. Final integrity checks
# ------------------------------------------------------------

pd.testing.assert_frame_equal(
    original_forecasts74,
    part8_forecasts
)

np.testing.assert_allclose(
    part8_error_diagnostics["RMSE"],
    part8_model_comparison.loc[
        part8_error_diagnostics.index, "RMSE"
    ],
    rtol=1e-10,
    atol=1e-10
)

assert len(part8_daily_errors) == 16 * 14
assert len(part8_horizon_errors) == 16 * 24
assert len(part8_ljung_box) == 16 * 3

assert len(part8_bootstrap_results) == (
    len(comparison_pairs74)
    * len(BLOCK_LENGTHS_DAYS)
    * 2
)

assert part8_bootstrap_results[
    "Holm_Adjusted_P_Value"
].between(0, 1).all()

assert all(
    (OUTPUT_DIR / filename).exists()
    for filename in outputs74
)

assert all(
    path.exists() for path in saved_figures74
)

elapsed74 = time.perf_counter() - step74_start

print("\n" + "=" * 75)
print("FINAL STATISTICAL ANALYSIS SUMMARY")
print("=" * 75)

print("Operational models:", len(models74))
print("Test observations:", len(actual74))
print("Daily forecast origins:", n_days74)
print("Daily diagnostic records:", len(part8_daily_errors))
print("Horizon diagnostic records:", len(part8_horizon_errors))
print("Ljung-Box tests:", len(part8_ljung_box))
print("Model comparison pairs:", len(comparison_pairs74))
print("Bootstrap replications per block length:",
      BOOTSTRAP_REPLICATIONS)
print("Bootstrap block lengths: 24, 48 and 72 hours")
print("Primary block length: 48 hours")
print("Total bootstrap comparison records:",
      len(part8_bootstrap_results))

print(
    "Significant primary comparisons after Holm:",
    part8_bootstrap_primary[
        "Significant_After_Holm"
    ].sum()
)

print("\nPRIMARY CHRONOS VS SARIMA COMPARISON")

display(
    part8_bootstrap_primary.loc[
        (
            part8_bootstrap_primary["Candidate"]
            == "Chronos_Bolt_Small"
        )
        & (
            part8_bootstrap_primary["Reference"]
            == "SARIMA"
        ),
        [
            "Loss",
            "Observed_Loss_Difference",
            "CI_95_Lower",
            "CI_95_Upper",
            "RMSE_Reduction_Pct",
            "Bootstrap_P_Value",
            "Holm_Adjusted_P_Value",
            "Interpretation"
        ]
    ].round(6)
)

print("\nMETHODOLOGICAL LIMITATIONS")
print("- Only 14 daily forecast origins are available.")
print("- Bootstrap inference is approximate and exploratory.")
print("- Circular blocks assume approximate stationarity.")
print("- Confidence intervals are pointwise, not simultaneous.")
print("- Normality and autocorrelation tests are descriptive.")
print("- Retrospective comparisons do not constitute model selection.")
print("- Failure to reject does not establish model equivalence.")

print("\nINTEGRITY CHECKS")
print("Original forecasts unchanged: PASSED")
print("Previously calculated RMSE reproduced: PASSED")
print("Daily and horizon alignment: PASSED")
print("Bootstrap result completeness: PASSED")
print("Models retrained: 0")
print("Model configurations changed: 0")
print("Test observations modified: 0")
print("CSV files saved:", len(outputs74))
print("Figures saved:", len(saved_figures74))
print(f"Execution time: {elapsed74:.2f} seconds")

print("\nSTEP 74.2 COMPLETED SUCCESSFULLY")
print("=" * 75)

# ===== Notebook cell 242 (zero-based) =====
# ============================================================
# STEP 75.2D: CORRECTED COMPARATIVE PREDICTION INTERVAL EVALUATION
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from IPython.display import display

step75_start = time.perf_counter()

# Use the centrally configured project directories
assert DATA_DIR.is_dir()
assert OUTPUT_DIR.is_dir()

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. Restore verified reference data
# ------------------------------------------------------------

part8_forecasts = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_forecasts.pkl"
)

part8_forecasts = part8_forecasts.sort_index()

part8_actual = part8_forecasts["Actual"]

train_clean = pd.read_pickle(
    DATA_DIR / "train_clean.pkl"
)

part8_peak_threshold = float(
    train_clean.quantile(0.90)
)

assert len(part8_actual) == 336
assert len(part8_forecasts.columns) - 1 == 16
assert part8_actual.index.is_unique
assert part8_actual.notna().all()

# Restore verified prediction interval sources
interval_files = {
    "SARIMA_Matched_90Day":
        ("SARIMA_Matched_efficient_test_forecasts.csv", 95),

    "SARIMAX_Calendar_90Day":
        ("SARIMAX_Calendar_Matched_efficient_test_forecasts.csv", 95),

    "SARIMAX_Historical_90Day":
        ("SARIMAX_Historical_Measured_efficient_test_forecasts.csv", 95),

    "SARIMA_AIC_Selected":
        ("aic_selected_sarima_test_forecasts.csv", 95),

    "Chronos_Bolt_Small":
        ("chronos_test_forecasts.csv", 80)
}

interval_sources = {}
precision_records = []

for model, (filename, nominal) in interval_files.items():

    path = OUTPUT_DIR / filename
    assert path.is_file(), f"Missing interval file: {filename}"

    source = pd.read_csv(path, index_col=0)
    source.index = pd.to_datetime(source.index)
    source = source.sort_index()

    lower_col = next(
        col for col in source.columns
        if col.lower().startswith("lower")
    )

    upper_col = next(
        col for col in source.columns
        if col.lower().startswith("upper")
    )

    assert source.index.equals(part8_actual.index)

    np.testing.assert_allclose(
        source["Actual"],
        part8_actual,
        rtol=1e-8,
        atol=1e-8
    )

    np.testing.assert_allclose(
        source["Forecast"],
        part8_forecasts[model],
        rtol=1e-6,
        atol=1e-6
    )

    interval_sources[model] = (
        filename, lower_col, upper_col, nominal
    )

    precision_records.append({
        "Model": model,
        "Source_File": filename,
        "Maximum_Forecast_Difference_kW": float(
            np.abs(
                source["Forecast"] - part8_forecasts[model]
            ).max()
        ),
        "Timestamp_Alignment": True,
        "Forecast_Values_Verified": True
    })

part8_interval_precision_audit = pd.DataFrame(
    precision_records
).set_index("Model")

print("Interval sources restored:", len(interval_sources))
print("Interval precision verification: Passed")

print("=" * 75)
print("CORRECTED COMPARATIVE PREDICTION INTERVAL EVALUATION")
print("=" * 75)

print("Test observations:", len(part8_actual))
print("Operational models:", len(part8_forecasts.columns) - 1)
print("Verified interval sources:", len(interval_sources))
print(f"Peak threshold: {part8_peak_threshold:.4f} kW")

# ------------------------------------------------------------
# 2. Verify and consolidate prediction intervals
# ------------------------------------------------------------

interval_frames = []
interval_audit_records = []

for model, specification in interval_sources.items():

    filename, lower_col, upper_col, nominal = specification

    source = pd.read_csv(
        OUTPUT_DIR / filename,
        index_col=0
    )

    source.index = pd.to_datetime(source.index)
    source = source.sort_index()

    nominal = float(nominal)

    if nominal > 1:
        nominal /= 100

    assert 0 < nominal < 1
    assert source.index.is_unique
    assert source.index.equals(part8_actual.index)

    np.testing.assert_allclose(
        source["Actual"],
        part8_actual,
        rtol=1e-8,
        atol=1e-8
    )

    # Allow harmless CSV serialization differences.
    np.testing.assert_allclose(
        source["Forecast"],
        part8_forecasts[model],
        rtol=1e-6,
        atol=1e-6
    )

    frame = pd.DataFrame(
        index=part8_actual.index
    )

    frame["Model"] = model
    frame["Actual"] = part8_actual

    # Use the verified full-precision point forecasts.
    frame["Forecast"] = part8_forecasts[model]

    # Preserve the original interval boundaries.
    frame["Lower"] = source[lower_col].astype(float)
    frame["Upper"] = source[upper_col].astype(float)

    frame["Nominal_Coverage_Pct"] = nominal * 100

    alpha = 1 - nominal

    assert np.isfinite(
        frame[
            ["Actual", "Forecast", "Lower", "Upper"]
        ].to_numpy()
    ).all()

    assert (frame["Upper"] >= frame["Lower"]).all()

    frame["Below_Lower"] = (
        frame["Actual"] < frame["Lower"]
    )

    frame["Above_Upper"] = (
        frame["Actual"] > frame["Upper"]
    )

    frame["Covered"] = ~(
        frame["Below_Lower"] |
        frame["Above_Upper"]
    )

    frame["Interval_Width_kW"] = (
        frame["Upper"] - frame["Lower"]
    )

    frame["Interval_Score"] = (
        frame["Interval_Width_kW"]
        + (2 / alpha) * np.maximum(
            frame["Lower"] - frame["Actual"], 0
        )
        + (2 / alpha) * np.maximum(
            frame["Actual"] - frame["Upper"], 0
        )
    )

    frame["Negative_Lower"] = frame["Lower"] < 0

    frame["Point_Outside_Interval"] = (
        (frame["Forecast"] < frame["Lower"]) |
        (frame["Forecast"] > frame["Upper"])
    )

    frame["Horizon"] = (
        np.arange(len(frame)) % 24
    ) + 1

    frame["Demand_Group"] = np.where(
        frame["Actual"] >= part8_peak_threshold,
        "Peak",
        "Non-Peak"
    )

    frame["Forecast_Date"] = frame.index.normalize()

    frame.index.name = "Datetime"

    interval_frames.append(frame.reset_index())

    interval_audit_records.append({
        "Model": model,
        "Source_File": filename,
        "Observations": len(frame),
        "Nominal_Coverage_Pct": nominal * 100,
        "Timestamp_Alignment": True,
        "Actual_Values_Verified": True,
        "Forecast_Values_Verified": True,
        "Maximum_Forecast_Difference_kW": float(
            np.abs(
                source["Forecast"] -
                part8_forecasts[model]
            ).max()
        ),
        "Missing_Values": int(
            frame.isna().sum().sum()
        ),
        "Crossed_Intervals": int(
            (frame["Lower"] > frame["Upper"]).sum()
        ),
        "Point_Outside_Interval": int(
            frame["Point_Outside_Interval"].sum()
        )
    })

    print(
        f"{model}: VERIFIED | "
        f"{nominal * 100:.0f}% nominal coverage"
    )

part8_interval_evaluation = pd.concat(
    interval_frames,
    ignore_index=True
)

part8_interval_source_audit = pd.DataFrame(
    interval_audit_records
).set_index("Model")

assert len(part8_interval_evaluation) == 1680

# ------------------------------------------------------------
# 3. Define interval evaluation metrics
# ------------------------------------------------------------

def summarise_prediction_intervals(group):

    nominal = group["Nominal_Coverage_Pct"].iloc[0]

    coverage = group["Covered"].mean() * 100

    return {
        "Observations": len(group),
        "Nominal_Coverage_Pct": nominal,
        "Empirical_Coverage_Pct": coverage,
        "Coverage_Gap_pp": coverage - nominal,
        "Absolute_Coverage_Gap_pp": abs(
            coverage - nominal
        ),
        "Covered_Observations": int(
            group["Covered"].sum()
        ),
        "Outside_Interval": int(
            (~group["Covered"]).sum()
        ),
        "Below_Lower_Count": int(
            group["Below_Lower"].sum()
        ),
        "Above_Upper_Count": int(
            group["Above_Upper"].sum()
        ),
        "Below_Lower_Pct": (
            group["Below_Lower"].mean() * 100
        ),
        "Above_Upper_Pct": (
            group["Above_Upper"].mean() * 100
        ),
        "Mean_Interval_Width_kW": (
            group["Interval_Width_kW"].mean()
        ),
        "Median_Interval_Width_kW": (
            group["Interval_Width_kW"].median()
        ),
        "Minimum_Interval_Width_kW": (
            group["Interval_Width_kW"].min()
        ),
        "Maximum_Interval_Width_kW": (
            group["Interval_Width_kW"].max()
        ),
        "Mean_Interval_Score": (
            group["Interval_Score"].mean()
        ),
        "Negative_Lower_Count": int(
            group["Negative_Lower"].sum()
        ),
        "Negative_Lower_Pct": (
            group["Negative_Lower"].mean() * 100
        ),
        "Point_Outside_Interval": int(
            group["Point_Outside_Interval"].sum()
        )
    }

# ------------------------------------------------------------
# 4. Overall interval performance
# ------------------------------------------------------------

summary_records = []

for model, group in part8_interval_evaluation.groupby(
    "Model", sort=False
):

    summary_records.append({
        "Model": model,
        **summarise_prediction_intervals(group)
    })

part8_interval_summary = pd.DataFrame(
    summary_records
).set_index("Model")

part8_interval_summary = (
    part8_interval_summary.sort_values(
        ["Nominal_Coverage_Pct", "Mean_Interval_Score"],
        ascending=[False, True]
    )
)

print("\nOVERALL PREDICTION INTERVAL PERFORMANCE")

display(part8_interval_summary.round(4))

# ------------------------------------------------------------
# 5. Comparisons at equal nominal coverage
# ------------------------------------------------------------

part8_interval_equal_nominal = (
    part8_interval_summary.copy()
)

for metric, rank_name in [
    (
        "Absolute_Coverage_Gap_pp",
        "Calibration_Rank"
    ),
    (
        "Mean_Interval_Width_kW",
        "Sharpness_Rank"
    ),
    (
        "Mean_Interval_Score",
        "Interval_Score_Rank"
    )
]:

    part8_interval_equal_nominal[rank_name] = (
        part8_interval_equal_nominal
        .groupby("Nominal_Coverage_Pct")[metric]
        .rank(method="min")
        .astype(int)
    )

part8_interval_equal_nominal[
    "Comparable_Models"
] = (
    part8_interval_equal_nominal
    .groupby("Nominal_Coverage_Pct")[
        "Mean_Interval_Score"
    ]
    .transform("size")
)

part8_interval_equal_nominal[
    "Cross_Model_Ranking_Applicable"
] = (
    part8_interval_equal_nominal[
        "Comparable_Models"
    ] > 1
)

rank_columns = [
    "Calibration_Rank",
    "Sharpness_Rank",
    "Interval_Score_Rank"
]

part8_interval_equal_nominal[rank_columns] = (
    part8_interval_equal_nominal[
        rank_columns
    ].astype("Int64")
)

part8_interval_equal_nominal.loc[
    ~part8_interval_equal_nominal[
        "Cross_Model_Ranking_Applicable"
    ],
    rank_columns
] = pd.NA

print("\nEQUAL-NOMINAL-COVERAGE COMPARISONS")

display(
    part8_interval_equal_nominal[[
        "Nominal_Coverage_Pct",
        "Empirical_Coverage_Pct",
        "Absolute_Coverage_Gap_pp",
        "Mean_Interval_Width_kW",
        "Mean_Interval_Score",
        "Comparable_Models",
        "Calibration_Rank",
        "Sharpness_Rank",
        "Interval_Score_Rank"
    ]].round(4)
)

# ------------------------------------------------------------
# 6. Horizon-dependent uncertainty
# ------------------------------------------------------------

horizon_records = []

for (model, horizon), group in (
    part8_interval_evaluation.groupby(
        ["Model", "Horizon"],
        sort=False
    )
):

    horizon_records.append({
        "Model": model,
        "Horizon": horizon,
        **summarise_prediction_intervals(group)
    })

part8_interval_horizon = pd.DataFrame(
    horizon_records
)

assert len(part8_interval_horizon) == 120

assert (
    part8_interval_horizon["Observations"] == 14
).all()

print("\nHORIZON-DEPENDENT UNCERTAINTY")

display(
    part8_interval_horizon[[
        "Model",
        "Horizon",
        "Observations",
        "Nominal_Coverage_Pct",
        "Empirical_Coverage_Pct",
        "Mean_Interval_Width_kW",
        "Mean_Interval_Score"
    ]].round(4)
)

# ------------------------------------------------------------
# 7. Peak and non-peak uncertainty
# ------------------------------------------------------------

regime_records = []

for (model, regime), group in (
    part8_interval_evaluation.groupby(
        ["Model", "Demand_Group"],
        sort=False
    )
):

    regime_records.append({
        "Model": model,
        "Demand_Group": regime,
        **summarise_prediction_intervals(group)
    })

part8_interval_regime = pd.DataFrame(
    regime_records
)

assert len(part8_interval_regime) == 10

print("\nPEAK AND NON-PEAK PREDICTION UNCERTAINTY")

display(
    part8_interval_regime[[
        "Model",
        "Demand_Group",
        "Observations",
        "Nominal_Coverage_Pct",
        "Empirical_Coverage_Pct",
        "Coverage_Gap_pp",
        "Below_Lower_Count",
        "Above_Upper_Count",
        "Mean_Interval_Width_kW",
        "Mean_Interval_Score"
    ]].round(4)
)

# ------------------------------------------------------------
# 8. Daily interval performance
# ------------------------------------------------------------

daily_records = []

for (model, date), group in (
    part8_interval_evaluation.groupby(
        ["Model", "Forecast_Date"],
        sort=False
    )
):

    daily_records.append({
        "Model": model,
        "Forecast_Date": date,
        **summarise_prediction_intervals(group)
    })

part8_interval_daily = pd.DataFrame(
    daily_records
)

assert len(part8_interval_daily) == 70

assert (
    part8_interval_daily["Observations"] == 24
).all()

# ------------------------------------------------------------
# 9. Plot settings
# ------------------------------------------------------------

interval_labels = {
    "SARIMA_Matched_90Day": "Matched SARIMA",
    "SARIMAX_Calendar_90Day": "Matched Calendar SARIMAX",
    "SARIMAX_Historical_90Day": "Historical SARIMAX",
    "SARIMA_AIC_Selected": "AIC-Selected SARIMA",
    "Chronos_Bolt_Small": "Chronos-Bolt Small"
}

interval_colors = {
    "SARIMA_Matched_90Day": "#4169A8",
    "SARIMAX_Calendar_90Day": "#6B8EC6",
    "SARIMAX_Historical_90Day": "#8064A2",
    "SARIMA_AIC_Selected": "#244A80",
    "Chronos_Bolt_Small": "#2E8B57"
}

interval_model_order = (
    part8_interval_summary.index.tolist()
)

plot_labels = [
    interval_labels[m]
    for m in interval_model_order
]

plot_colors = [
    interval_colors[m]
    for m in interval_model_order
]

saved_interval_figures = []

def save_interval_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    saved_interval_figures.append(filename)

    plt.show()
    plt.close(fig)

# ------------------------------------------------------------
# 10. Calibration and boundary violations
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2, figsize=(17, 6)
)

positions = np.arange(len(interval_model_order))

summary = part8_interval_summary

axes[0].barh(
    positions,
    summary["Empirical_Coverage_Pct"],
    color=plot_colors,
    alpha=0.85
)

axes[0].scatter(
    summary["Nominal_Coverage_Pct"],
    positions,
    marker="|",
    s=250,
    color="black",
    label="Nominal coverage",
    zorder=3
)

for i, value in enumerate(
    summary["Empirical_Coverage_Pct"]
):

    axes[0].text(
        value - 1,
        i,
        f"{value:.1f}%",
        ha="right",
        va="center",
        color="white",
        fontweight="bold"
    )

axes[0].set_yticks(positions, plot_labels)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 105)
axes[0].set_xlabel("Coverage (%)")
axes[0].set_title("Nominal versus Empirical Coverage")
axes[0].legend(loc="lower left")
axes[0].grid(axis="x", alpha=0.2)

axes[1].barh(
    positions,
    summary["Below_Lower_Pct"],
    color="#4169A8",
    label="Below lower bound"
)

axes[1].barh(
    positions,
    summary["Above_Upper_Pct"],
    left=summary["Below_Lower_Pct"],
    color="#E67E22",
    label="Above upper bound"
)

axes[1].scatter(
    100 - summary["Nominal_Coverage_Pct"],
    positions,
    marker="|",
    s=250,
    color="black",
    label="Nominal miscoverage",
    zorder=3
)

axes[1].set_yticks(positions, plot_labels)
axes[1].invert_yaxis()
axes[1].set_xlabel("Observations outside interval (%)")
axes[1].set_title("Prediction Interval Boundary Violations")
axes[1].legend()
axes[1].grid(axis="x", alpha=0.2)

fig.suptitle(
    "Comparative Prediction Interval Calibration",
    fontsize=16,
    fontweight="bold"
)

save_interval_figure(
    fig,
    "part8_interval_calibration.png"
)

# ------------------------------------------------------------
# 11. Equal-coverage sharpness and interval scores
# ------------------------------------------------------------

nominal_levels = sorted(
    summary["Nominal_Coverage_Pct"].unique(),
    reverse=True
)

fig, axes = plt.subplots(
    len(nominal_levels),
    2,
    figsize=(17, 10),
    squeeze=False
)

for row, nominal in enumerate(nominal_levels):

    subset = summary.loc[
        np.isclose(
            summary["Nominal_Coverage_Pct"],
            nominal
        )
    ]

    labels = [
        interval_labels[m]
        for m in subset.index
    ]

    colors = [
        interval_colors[m]
        for m in subset.index
    ]

    for col, metric, title, xlabel in [
        (
            0,
            "Mean_Interval_Width_kW",
            "Interval Width",
            "Mean interval width (kW)"
        ),
        (
            1,
            "Mean_Interval_Score",
            "Interval Score",
            "Mean interval score"
        )
    ]:

        ax = axes[row, col]

        bars = ax.barh(
            labels,
            subset[metric],
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4
        )

        ax.set_xlim(
            0, subset[metric].max() * 1.20
        )

        ax.invert_yaxis()
        ax.set_xlabel(xlabel)

        ax.set_title(
            f"{nominal:.0f}% Nominal: {title}"
        )

        ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Prediction Interval Sharpness and Scores\n"
    "Comparisons restricted to equal nominal coverage",
    fontsize=16,
    fontweight="bold"
)

save_interval_figure(
    fig,
    "part8_interval_sharpness_scores.png"
)

# ------------------------------------------------------------
# 12. Actual demand and prediction intervals
# ------------------------------------------------------------

fig, axes = plt.subplots(
    len(interval_model_order),
    1,
    figsize=(18, 17),
    sharex=True
)

for ax, model in zip(
    axes, interval_model_order
):

    group = part8_interval_evaluation.loc[
        part8_interval_evaluation["Model"] == model
    ].sort_values("Datetime")

    color = interval_colors[model]

    nominal = summary.loc[
        model, "Nominal_Coverage_Pct"
    ]

    coverage = summary.loc[
        model, "Empirical_Coverage_Pct"
    ]

    ax.fill_between(
        group["Datetime"],
        group["Lower"],
        group["Upper"],
        color=color,
        alpha=0.20,
        label=f"{nominal:.0f}% prediction interval"
    )

    ax.plot(
        group["Datetime"],
        group["Forecast"],
        color=color,
        linewidth=1.2,
        label="Forecast"
    )

    ax.plot(
        group["Datetime"],
        group["Actual"],
        color="black",
        linewidth=1.1,
        label="Actual"
    )

    outside = group.loc[~group["Covered"]]

    ax.scatter(
        outside["Datetime"],
        outside["Actual"],
        color="firebrick",
        s=15,
        zorder=4,
        label="Outside interval"
    )

    ax.axhline(
        0,
        color="grey",
        linestyle="--",
        linewidth=0.8
    )

    ax.set_title(
        f"{interval_labels[model]} | "
        f"Nominal: {nominal:.0f}% | "
        f"Empirical: {coverage:.2f}%"
    )

    ax.set_ylabel("Demand (kW)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.15)

axes[-1].set_xlabel("Test date")

fig.suptitle(
    "Actual Electricity Demand and Prediction Intervals",
    fontsize=16,
    fontweight="bold"
)

save_interval_figure(
    fig,
    "part8_prediction_interval_forecasts.png"
)

# ------------------------------------------------------------
# 13. Horizon-dependent coverage and width
# ------------------------------------------------------------

fig, axes = plt.subplots(
    len(nominal_levels),
    2,
    figsize=(17, 10),
    squeeze=False
)

for row, nominal in enumerate(nominal_levels):

    models = summary.index[
        np.isclose(
            summary["Nominal_Coverage_Pct"],
            nominal
        )
    ]

    for model in models:

        group = part8_interval_horizon.loc[
            part8_interval_horizon["Model"] == model
        ].sort_values("Horizon")

        for col, metric in [
            (0, "Empirical_Coverage_Pct"),
            (1, "Mean_Interval_Width_kW")
        ]:

            axes[row, col].plot(
                group["Horizon"],
                group[metric],
                marker="o",
                markersize=3,
                color=interval_colors[model],
                label=interval_labels[model]
            )

    axes[row, 0].axhline(
        nominal,
        color="black",
        linestyle="--",
        label="Nominal coverage"
    )

    axes[row, 0].set_ylim(0, 105)

    axes[row, 0].set_ylabel(
        "Empirical coverage (%)"
    )

    axes[row, 1].set_ylabel(
        "Mean interval width (kW)"
    )

    axes[row, 0].set_title(
        f"{nominal:.0f}% Intervals: Horizon Coverage"
    )

    axes[row, 1].set_title(
        f"{nominal:.0f}% Intervals: Horizon Width"
    )

    for ax in axes[row]:

        ax.set_xticks(range(1, 25))
        ax.set_xlabel("Forecast horizon (hours)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

fig.suptitle(
    "Horizon-Dependent Prediction Uncertainty\n"
    "14 observations per forecast horizon",
    fontsize=16,
    fontweight="bold"
)

save_interval_figure(
    fig,
    "part8_interval_horizon_comparison.png"
)

# ------------------------------------------------------------
# 14. Peak and non-peak uncertainty
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(17, 7)
)

bar_height = 0.34

for regime, offset, color in [
    ("Peak", -bar_height / 2, "#E67E22"),
    ("Non-Peak", bar_height / 2, "#4169A8")
]:

    subset = (
        part8_interval_regime.loc[
            part8_interval_regime["Demand_Group"]
            == regime
        ]
        .set_index("Model")
        .reindex(interval_model_order)
    )

    axes[0].barh(
        positions + offset,
        subset["Empirical_Coverage_Pct"],
        height=bar_height,
        color=color,
        label=regime
    )

    axes[1].barh(
        positions + offset,
        subset["Mean_Interval_Width_kW"],
        height=bar_height,
        color=color,
        label=regime
    )

axes[0].scatter(
    summary["Nominal_Coverage_Pct"],
    positions,
    marker="|",
    s=220,
    color="black",
    label="Nominal coverage",
    zorder=3
)

axes[0].set_xlim(0, 105)
axes[0].set_xlabel("Empirical coverage (%)")
axes[0].set_title("Coverage by Demand Regime")

axes[1].set_xlabel("Mean interval width (kW)")
axes[1].set_title("Interval Width by Demand Regime")

for ax in axes:

    ax.set_yticks(positions, plot_labels)
    ax.invert_yaxis()
    ax.legend()
    ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Prediction Uncertainty During Peak and Non-Peak Demand\n"
    f"Training-based peak threshold: "
    f"{part8_peak_threshold:.4f} kW",
    fontsize=16,
    fontweight="bold"
)

save_interval_figure(
    fig,
    "part8_interval_demand_regime.png"
)

# ------------------------------------------------------------
# 15. Physical plausibility
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(12, 6)
)

bars = ax.barh(
    plot_labels,
    summary["Negative_Lower_Pct"],
    color=plot_colors
)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=4
)

ax.set_xlim(0, 110)
ax.invert_yaxis()

ax.set_xlabel("Negative lower bounds (%)")

ax.set_title(
    "Physical Plausibility of Native Prediction Intervals",
    fontsize=15,
    fontweight="bold"
)

ax.grid(axis="x", alpha=0.2)

save_interval_figure(
    fig,
    "part8_interval_physical_plausibility.png"
)

# ------------------------------------------------------------
# 16. Save corrected evaluation outputs
# ------------------------------------------------------------

interval_output_tables = {
    "part8_interval_evaluation.csv":
        part8_interval_evaluation,

    "part8_interval_summary.csv":
        part8_interval_summary,

    "part8_interval_equal_nominal_comparison.csv":
        part8_interval_equal_nominal,

    "part8_interval_horizon.csv":
        part8_interval_horizon,

    "part8_interval_regime.csv":
        part8_interval_regime,

    "part8_interval_daily.csv":
        part8_interval_daily,

    "part8_interval_source_audit.csv":
        part8_interval_source_audit,

    "part8_interval_precision_audit.csv":
        part8_interval_precision_audit
}

for filename, table in interval_output_tables.items():

    table.to_csv(
        OUTPUT_DIR / filename,
        index=not isinstance(
            table.index, pd.RangeIndex
        )
    )

part8_interval_evaluation.to_pickle(
    OUTPUT_DIR / "part8_interval_evaluation.pkl"
)

# ------------------------------------------------------------
# 17. Final integrity checks
# ------------------------------------------------------------

assert len(part8_interval_summary) == 5

assert (
    part8_interval_summary["Observations"] == 336
).all()

assert (
    part8_interval_summary["Covered_Observations"]
    + part8_interval_summary["Outside_Interval"]
    == 336
).all()

assert (
    part8_interval_summary["Below_Lower_Count"]
    + part8_interval_summary["Above_Upper_Count"]
    == part8_interval_summary["Outside_Interval"]
).all()

assert (
    part8_interval_source_audit["Missing_Values"] == 0
).all()

assert (
    part8_interval_source_audit["Crossed_Intervals"] == 0
).all()

assert part8_interval_source_audit[
    "Forecast_Values_Verified"
].all()

assert part8_interval_source_audit[
    "Timestamp_Alignment"
].all()

assert (
    part8_interval_evaluation["Interval_Width_kW"] >= 0
).all()

assert (
    part8_interval_evaluation["Interval_Score"] >= 0
).all()

# ------------------------------------------------------------
# 18. Final evaluation summary
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("FINAL CORRECTED PREDICTION INTERVAL EVALUATION SUMMARY")
print("=" * 75)

print("Operational point forecasting models: 16")

print(
    "Models with verified prediction intervals:",
    len(part8_interval_summary)
)

print(
    "Total interval observations:",
    len(part8_interval_evaluation)
)

for nominal in nominal_levels:

    subset = summary.loc[
        np.isclose(
            summary["Nominal_Coverage_Pct"],
            nominal
        )
    ]

    print(
        f"\n{nominal:.0f}% nominal coverage: "
        f"{len(subset)} model(s)"
    )

    for model, result in subset.iterrows():

        print(
            f"  {model}: "
            f"Coverage = "
            f"{result['Empirical_Coverage_Pct']:.4f}%"
            f" | Width = "
            f"{result['Mean_Interval_Width_kW']:.4f}"
            f" | Score = "
            f"{result['Mean_Interval_Score']:.4f}"
        )

print("\nPHYSICAL PLAUSIBILITY")

display(
    summary[[
        "Negative_Lower_Count",
        "Negative_Lower_Pct",
        "Point_Outside_Interval"
    ]].round(4)
)

print("\nSOURCE VERIFICATION")

display(part8_interval_source_audit)

print("\nCSV files saved:", len(interval_output_tables))
print("Pickle files saved: 1")
print("Figures saved:", len(saved_interval_figures))

print("Missing interval values: 0")
print("Crossed intervals: 0")
print("Original forecast sources modified: NO")
print("Original prediction intervals modified: NO")
print("Model retraining: NO")
print("Model selection changed: NO")
print("Cross-nominal interval score ranking: NO")

print(
    "Elapsed time:",
    f"{time.perf_counter() - step75_start:.2f} seconds"
)

print("=" * 75)
print("STEP 75.2D COMPLETED SUCCESSFULLY")
print("=" * 75)

# ===== Notebook cell 245 (zero-based) =====
# Verify saved project files before final forecast consolidation

import pandas as pd

print("=" * 75)
print("PROJECT FILE VERIFICATION")
print("=" * 75)

# Use the directories defined in the central project setup
project_directories = {
    "Project": PROJECT_DIR,
    "Data": DATA_DIR,
    "Outputs": OUTPUT_DIR,
    "Models": MODEL_DIR,
    "Figures": FIGURE_DIR
}

print("\nProject directories:")

for name, path in project_directories.items():
    print(f"{name}: {'FOUND' if path.is_dir() else 'NOT FOUND'}")

    assert path.is_dir(), f"Missing directory: {path}"


# Check files required for final forecast consolidation
required_files = [
    OUTPUT_DIR / "part8_operational_model_comparison.pkl",
    OUTPUT_DIR / "part8_operational_model_comparison.csv",
    OUTPUT_DIR / "part8_operational_forecasts.pkl",
    OUTPUT_DIR / "part8_interval_summary.csv",
    OUTPUT_DIR / "model_results.pkl",
    DATA_DIR / "hourly_dataset.pkl",
    DATA_DIR / "train_clean.pkl",
    DATA_DIR / "test_dataset.pkl"
]

print("\nRequired project files:")

missing_files = []

for path in required_files:

    if path.is_file():
        print(f"FOUND: {path.name} ({path.stat().st_size:,} bytes)")

    else:
        missing_files.append(path)
        print(f"MISSING: {path.name}")

assert not missing_files, f"Missing required files: {missing_files}"


# Verify the saved operational model comparison
recovered_comparison = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_model_comparison.pkl"
)

assert len(recovered_comparison) == 16
assert recovered_comparison.index.is_unique

print("\nOperational model comparison:")
display(recovered_comparison.round(4))


# Summarise verification results
print("\n" + "=" * 75)
print("PROJECT VERIFICATION SUMMARY")
print("=" * 75)

print("Required files found:", len(required_files))
print("Missing files:", len(missing_files))
print("Operational models:", len(recovered_comparison))
print("Comparison shape:", recovered_comparison.shape)
print("Project directories changed: No")
print("Existing files overwritten: No")
print("Model retraining: No")
print("All verification checks passed.")

# ===== Notebook cell 246 (zero-based) =====
# Verify project paths and operational model availability

import pandas as pd

print("=" * 75)
print("FINAL PROJECT PATH VERIFICATION")
print("=" * 75)

# Use the centrally configured project directories
required_files = [
    OUTPUT_DIR / "part8_operational_model_comparison.pkl",
    OUTPUT_DIR / "part8_operational_model_comparison.csv",
    OUTPUT_DIR / "part8_operational_forecasts.pkl",
    OUTPUT_DIR / "part8_interval_summary.csv",
    OUTPUT_DIR / "model_results.pkl",
    DATA_DIR / "hourly_dataset.pkl",
    DATA_DIR / "train_clean.pkl",
    DATA_DIR / "test_dataset.pkl"
]

# Confirm that all required files are available
for path in required_files:

    assert path.is_file(), f"Missing file: {path.name}"

    print(f"FOUND: {path.name}")


# Load the operational model comparison
part8_comparison = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_model_comparison.pkl"
)

# Verify model availability and eligibility
assert len(part8_comparison) == 16
assert part8_comparison.index.is_unique
assert part8_comparison["Operational"].all()


# Summarise project readiness
print("\n" + "=" * 75)
print("FINAL PROJECT VERIFICATION SUMMARY")
print("=" * 75)

print("Project path:", PROJECT_DIR)
print("Required files verified:", len(required_files))
print("Operational models:", len(part8_comparison))
print("Unique model names:", part8_comparison.index.is_unique)
print("All models operational:", part8_comparison["Operational"].all())

print("Project directories changed: No")
print("Filesystem modifications: No")
print("Existing files overwritten: No")
print("Model retraining: No")

print("\nAll verification checks passed.")

# ===== Notebook cell 247 (zero-based) =====
# Step 76.2I - Recover the original SARIMAX forecast

import gc
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from IPython.display import display

start_time = time.perf_counter()

# Clear large objects from the previous recovery attempt
for name in [
    "sarimax_latest_state",
    "sarimax_recovery_model",
    "predicted_state",
    "predicted_cov",
    "sarimax_prediction"
]:
    globals().pop(name, None)

gc.collect()

# Use the centrally configured project directories
assert DATA_DIR.is_dir()
assert MODEL_DIR.is_dir()
assert OUTPUT_DIR.is_dir()

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

saved_model = pd.read_pickle(
    MODEL_DIR / "final_sarimax_fit.pkl"
)

parameters = saved_model.params.copy()

hourly = pd.read_pickle(DATA_DIR / "hourly_dataset.pkl")
train = pd.read_pickle(DATA_DIR / "train_clean.pkl")
test = pd.read_pickle(DATA_DIR / "test_dataset.pkl")

target = "Global_active_power"

if isinstance(train, pd.DataFrame):
    train = train[target]

if isinstance(test, pd.DataFrame):
    test = test[target]

# Include all observations available at the forecast origin
extra_history = hourly.loc[
    hourly.index > test.index.max(), target
]

history = pd.concat([
    train, test, extra_history
]).sort_index().asfreq("h")

history.name = saved_model.model.endog_names

assert len(history) == 34587
assert history.index.is_unique
assert np.isfinite(history).all()

forecast_origin = history.index[-1]

future_index = pd.date_range(
    forecast_origin + pd.Timedelta(hours=1),
    periods=24,
    freq="h"
)

assert forecast_origin == pd.Timestamp("2010-11-26 20:00")
assert future_index.intersection(hourly.index).empty

print("Historical observations:", len(history))
print("Forecast origin:", forecast_origin)

# Recreate the original calendar features
def create_sarimax_exog(index):

    features = pd.DataFrame(index=index)

    features["Weekend"] = (
        index.dayofweek >= 5
    ).astype(float)

    hour_of_week = index.dayofweek * 24 + index.hour

    for k in range(1, 4):
        angle = 2 * np.pi * k * hour_of_week / 168

        features[f"Weekly_Sin_{k}"] = np.sin(angle)
        features[f"Weekly_Cos_{k}"] = np.cos(angle)

    return features.astype(float)


historical_features = create_sarimax_exog(history.index)
future_features = create_sarimax_exog(future_index)

# Check that the recreated features match the original ones
for filename, index in [
    ("sarimax_training_exog.csv", train.index),
    ("sarimax_test_exog.csv", test.index)
]:
    saved_features = pd.read_csv(
        OUTPUT_DIR / filename,
        index_col=0,
        parse_dates=True
    )

    assert saved_features.index.equals(index)

    np.testing.assert_allclose(
        historical_features.loc[index].values,
        saved_features[historical_features.columns].values,
        atol=1e-8,
        rtol=1e-8
    )

assert historical_features.columns.tolist() == (
    saved_model.model.exog_names
)

print("Calendar features verified.")

# Reconstruct the model using its original specification
model = saved_model.model.clone(
    endog=history,
    exog=historical_features
)

assert model.param_names == saved_model.model.param_names

# Keep the filtering information needed for prediction
model.ssm.set_conserve_memory(conserve_memory=0)

print("\nReconstructing the model state...")

filter_start = time.perf_counter()

# Filtering updates the state without fitting new parameters
results = model.filter(
    parameters.values,
    transformed=True,
    cov_type="none",
    low_memory=False
)

filter_seconds = time.perf_counter() - filter_start

np.testing.assert_array_equal(
    np.asarray(results.params),
    parameters.values
)

print("Original parameters preserved.")
print(f"Filtering time: {filter_seconds:.2f} seconds")

# Forecast the next 24 hours
prediction_start = time.perf_counter()

prediction = results.get_forecast(
    steps=24,
    exog=future_features
)

point_forecast = prediction.predicted_mean
intervals = prediction.conf_int(alpha=0.05)

prediction_seconds = time.perf_counter() - prediction_start

assert point_forecast.index.equals(future_index)
assert intervals.index.equals(future_index)

future_forecast = pd.DataFrame({
    "Forecast_kW": point_forecast.to_numpy(),
    "Lower_95_kW": intervals.iloc[:, 0].to_numpy(),
    "Upper_95_kW": intervals.iloc[:, 1].to_numpy()
}, index=future_index)

future_forecast["Interval_Width_kW"] = (
    future_forecast["Upper_95_kW"]
    - future_forecast["Lower_95_kW"]
)

future_forecast.index.name = "Datetime"

# Check the forecast before saving anything
print("\nForecast numerical checks:")

display(pd.DataFrame({
    "Missing": future_forecast.isna().sum(),
    "Finite": np.isfinite(future_forecast).sum()
}))

assert future_forecast.shape == (24, 4)

assert np.isfinite(future_forecast.values).all(), (
    "Forecast still contains non-finite values."
)

forecast = future_forecast["Forecast_kW"]
lower = future_forecast["Lower_95_kW"]
upper = future_forecast["Upper_95_kW"]
width = future_forecast["Interval_Width_kW"]

assert (lower <= forecast).all()
assert (forecast <= upper).all()
assert (forecast >= 0).all()

print("\nOriginal SARIMAX next-24-hour forecast:")
display(future_forecast.round(4))

# Summarise the predicted demand
summary = pd.DataFrame([{
    "Model": "SARIMAX",
    "Forecast_Origin": forecast_origin,
    "Forecast_Start": future_index[0],
    "Forecast_End": future_index[-1],
    "Forecast_Hours": len(forecast),
    "Mean_Demand_kW": forecast.mean(),
    "Minimum_Demand_kW": forecast.min(),
    "Minimum_Time": forecast.idxmin(),
    "Peak_Demand_kW": forecast.max(),
    "Peak_Time": forecast.idxmax(),
    "Total_Energy_kWh": forecast.sum(),
    "Nominal_Interval_Coverage_Pct": 95,
    "Mean_Interval_Width_kW": width.mean(),
    "Minimum_Interval_Width_kW": width.min(),
    "Maximum_Interval_Width_kW": width.max(),
    "Negative_Forecasts": int((forecast < 0).sum()),
    "Negative_Lower_Bounds": int((lower < 0).sum()),
    "Crossed_Intervals": int((lower > upper).sum()),
    "State_Update_Seconds": filter_seconds,
    "Forecast_Seconds": prediction_seconds,
    "Model_Retrained": False,
    "Actual_Observations_Available": False
}]).set_index("Model")

print("\nForecast summary:")
display(summary.T)

# Compare the original and matched calendar SARIMAX models
matched = pd.read_csv(
    OUTPUT_DIR / "SARIMAX_Calendar_Matched_next_24_hours.csv",
    index_col=0,
    parse_dates=True
)

assert matched.index.equals(future_index)

difference = forecast - matched["Forecast_kW"]

print("\nOriginal vs matched calendar SARIMAX:")
print(f"Mean absolute difference: {difference.abs().mean():.4f} kW")
print(f"Original total energy: {forecast.sum():.4f} kWh")
print(f"Matched total energy: {matched['Forecast_kW'].sum():.4f} kWh")

# Save the recovered forecast separately
future_forecast.to_csv(
    OUTPUT_DIR / "original_sarimax_next_24_hours.csv"
)

future_forecast.to_pickle(
    OUTPUT_DIR / "original_sarimax_future_forecast.pkl"
)

summary.to_csv(
    OUTPUT_DIR / "original_sarimax_future_summary.csv"
)

# Plot the forecast and its prediction interval
fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    future_index, forecast,
    color="royalblue",
    marker="o",
    label="Original SARIMAX"
)

ax.fill_between(
    future_index, lower, upper,
    color="royalblue",
    alpha=0.18,
    label="95% prediction interval"
)

ax.plot(
    future_index,
    matched["Forecast_kW"],
    color="darkorange",
    linestyle="--",
    label="Matched Calendar SARIMAX"
)

ax.axhline(0, color="grey", linestyle=":", linewidth=1)

ax.set_title("Original SARIMAX: Next-24-Hour Demand Forecast")
ax.set_xlabel("Forecast timestamp")
ax.set_ylabel("Electricity demand (kW)")
ax.legend()
ax.grid(alpha=0.2)

fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "original_sarimax_next_24_hours.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Keep the verified forecasts and release large model objects
original_sarimax_future_forecast = future_forecast.copy()
original_sarimax_future_summary = summary.copy()

del results, model, prediction
gc.collect()

print("\n" + "=" * 65)
print("RECOVERY SUMMARY")
print("=" * 65)

print("Forecast hours:", len(future_forecast))
print("Missing values:", future_forecast.isna().sum().sum())
print("Negative point forecasts:", (forecast < 0).sum())
print("Negative lower bounds:", (lower < 0).sum())
print("Crossed intervals:", (lower > upper).sum())
print("Original parameters preserved: Yes")
print("Model retraining: No")
print("Model selection changed: No")
print("Original test results modified: No")
print("Future actual observations used: No")
print("Forecast files saved: 3")
print("Figures saved: 1")
print(f"Execution time: {time.perf_counter() - start_time:.2f} seconds")

print("\nSTEP 76.2I COMPLETED SUCCESSFULLY")

# ===== Notebook cell 248 (zero-based) =====
# Step 76.2J - Final comparison of next-24-hour forecasts

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from pathlib import Path
from IPython.display import display

start_time = time.perf_counter()

# Use the centrally configured project directories
assert DATA_DIR.is_dir()
assert OUTPUT_DIR.is_dir()

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load the model comparison and observed electricity demand
part8_comparison = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_model_comparison.pkl"
)

hourly = pd.read_pickle(DATA_DIR / "hourly_dataset.pkl")
train = pd.read_pickle(DATA_DIR / "train_clean.pkl")
test = pd.read_pickle(DATA_DIR / "test_dataset.pkl")

target = "Global_active_power"

if isinstance(train, pd.DataFrame):
    train = train[target]

if isinstance(test, pd.DataFrame):
    test = test[target]

extra_history = hourly.loc[
    hourly.index > test.index.max(), target
]

part8_complete_history = pd.concat([
    train, test, extra_history
]).sort_index().asfreq("h")

assert len(part8_complete_history) == 34587
assert part8_complete_history.index.is_unique
assert np.isfinite(part8_complete_history).all()

part8_future_origin = part8_complete_history.index[-1]

part8_future_index = pd.date_range(
    part8_future_origin + pd.Timedelta(hours=1),
    periods=24,
    freq="h"
)

assert part8_future_origin == pd.Timestamp(
    "2010-11-26 20:00:00"
)

assert part8_future_index.intersection(hourly.index).empty

part8_models = part8_comparison.index.tolist()

assert len(part8_models) == 16

print("FINAL NEXT-24-HOUR FORECAST COMPARISON")
print("-" * 65)
print("Historical observations:", len(part8_complete_history))
print("Forecast origin:", part8_future_origin)
print("Forecast start:", part8_future_index[0])
print("Forecast end:", part8_future_index[-1])

# Shorter model names for the figures
model_labels = {
    "Mean": "Mean",
    "Naive": "Naive",
    "Seasonal_Naive": "Daily Seasonal Naive",
    "Weekly_Naive": "Weekly Naive",
    "Drift": "Drift",
    "SARIMA": "SARIMA",
    "SARIMAX": "SARIMAX",
    "SARIMA_AIC_Selected": "AIC-Selected SARIMA",
    "SARIMA_Matched_90Day": "Matched SARIMA",
    "SARIMAX_Calendar_90Day": "Matched Calendar SARIMAX",
    "SARIMAX_Historical_90Day": "Historical SARIMAX",
    "XGBoost_Calendar": "XGBoost Calendar",
    "XGBoost_Lags": "XGBoost Lags",
    "XGBoost_Rolling": "XGBoost Rolling",
    "XGBoost_Historical_Measured": "XGBoost Historical",
    "Chronos_Bolt_Small": "Chronos-Bolt Small"
}

family_colors = {
    "Benchmark": "#808080",
    "Statistical": "#4472C4",
    "Feature-Based": "#ED8936",
    "Foundation": "#2E8B57"
}

part8_future_forecasts = pd.DataFrame(
    index=part8_future_index
)

part8_future_intervals = {}
part8_future_sources = {}

source_checks = []
file_checks = []

# Read saved forecasts without changing their values
def read_forecast_csv(filename):

    data = pd.read_csv(
        OUTPUT_DIR / filename,
        index_col=0,
        parse_dates=True
    )

    assert data.index.equals(part8_future_index), filename

    return data


# Register each forecast and verify any duplicate sources
def add_forecast(model, values, source):

    assert model in part8_models
    assert values.index.equals(part8_future_index)

    values = values.astype(float)

    assert len(values) == 24
    assert np.isfinite(values).all()
    assert (values >= 0).all()

    if model in part8_future_forecasts.columns:

        difference = np.max(np.abs(
            part8_future_forecasts[model].values
            - values.values
        ))

        np.testing.assert_allclose(
            part8_future_forecasts[model].values,
            values.values,
            atol=1e-6,
            rtol=1e-6
        )

        status = "Duplicate verified"

    else:

        part8_future_forecasts[model] = values
        part8_future_sources[model] = source

        difference = 0.0
        status = "Registered"

    file_checks.append({
        "File": source,
        "Model": model,
        "Status": status,
        "Maximum_Point_Difference_kW": difference
    })


# Register native prediction intervals
def add_interval(model, data, lower_col, upper_col,
                 coverage, source):

    assert data.index.equals(part8_future_index)

    bounds = pd.DataFrame({
        "Forecast": part8_future_forecasts[model],
        "Lower": data[lower_col].astype(float),
        "Upper": data[upper_col].astype(float),
        "Nominal_Coverage": coverage
    })

    assert np.isfinite(bounds.values).all()
    assert (bounds["Lower"] <= bounds["Upper"]).all()

    assert (
        bounds["Forecast"] >= bounds["Lower"] - 1e-6
    ).all()

    assert (
        bounds["Forecast"] <= bounds["Upper"] + 1e-6
    ).all()

    if model in part8_future_intervals:

        previous = part8_future_intervals[model]

        assert previous["Nominal_Coverage"].eq(coverage).all()

        np.testing.assert_allclose(
            previous[["Lower", "Upper"]].values,
            bounds[["Lower", "Upper"]].values,
            atol=1e-6,
            rtol=1e-6
        )

    else:

        part8_future_intervals[model] = bounds

    file_checks.append({
        "File": source,
        "Model": model,
        "Status": "Prediction interval verified",
        "Maximum_Point_Difference_kW": np.nan
    })


# 1. Generate the five benchmark forecasts
history = part8_complete_history
steps = np.arange(1, 25)

benchmark_forecasts = {
    "Mean": np.repeat(history.mean(), 24),
    "Naive": np.repeat(history.iloc[-1], 24),
    "Seasonal_Naive": history.iloc[-24:].values,
    "Weekly_Naive": history.iloc[-168:-144].values,
    "Drift": (
        history.iloc[-1]
        + steps * (history.iloc[-1] - history.iloc[0])
        / (len(history) - 1)
    )
}

for model, values in benchmark_forecasts.items():

    add_forecast(
        model,
        pd.Series(values, index=part8_future_index),
        "Complete observed history"
    )


# 2. Load the saved statistical forecasts
statistical_forecasts = pd.read_pickle(
    OUTPUT_DIR / "final_sarimax_future_forecasts.pkl"
)

statistical_mapping = {
    "SARIMA": "SARIMA",
    "SARIMA_Matched": "SARIMA_Matched_90Day",
    "SARIMAX_Calendar_Matched": "SARIMAX_Calendar_90Day",
    "SARIMAX_Historical_Measured": "SARIMAX_Historical_90Day"
}

for saved_name, model in statistical_mapping.items():

    data = statistical_forecasts[saved_name]

    add_forecast(
        model,
        data["Forecast_kW"],
        "final_sarimax_future_forecasts.pkl"
    )

    add_interval(
        model, data,
        "Lower_95_kW", "Upper_95_kW",
        95,
        "final_sarimax_future_forecasts.pkl"
    )

# Verify the individual CSV files against the pickle
statistical_files = {
    "SARIMA": "full_training_sarima_next_24_hours.csv",
    "SARIMA_Matched_90Day":
        "SARIMA_Matched_next_24_hours.csv",
    "SARIMAX_Calendar_90Day":
        "SARIMAX_Calendar_Matched_next_24_hours.csv",
    "SARIMAX_Historical_90Day":
        "SARIMAX_Historical_Measured_next_24_hours.csv"
}

for model, filename in statistical_files.items():

    data = read_forecast_csv(filename)

    add_forecast(model, data["Forecast_kW"], filename)

    add_interval(
        model, data,
        "Lower_95_kW", "Upper_95_kW",
        95, filename
    )

# Check the previously saved statistical comparison
filename = "final_sarimax_future_comparison.csv"
data = read_forecast_csv(filename)

for saved_name, model in statistical_mapping.items():

    add_forecast(model, data[saved_name], filename)


# 3. Load original SARIMAX and AIC-selected SARIMA
additional_models = {
    "SARIMAX": (
        "original_sarimax_future_forecast.pkl",
        "original_sarimax_next_24_hours.csv"
    ),
    "SARIMA_AIC_Selected": (
        "aic_selected_sarima_future_forecast.pkl",
        "aic_selected_sarima_next_24_hours.csv"
    )
}

for model, filenames in additional_models.items():

    pickle_file, csv_file = filenames

    for filename in filenames:

        if filename.endswith(".pkl"):
            data = pd.read_pickle(OUTPUT_DIR / filename)
        else:
            data = read_forecast_csv(filename)

        add_forecast(model, data["Forecast_kW"], filename)

        add_interval(
            model, data,
            "Lower_95_kW", "Upper_95_kW",
            95, filename
        )


# 4. Load the four operational XGBoost forecasts
xgb_models = [
    "XGBoost_Calendar",
    "XGBoost_Lags",
    "XGBoost_Rolling",
    "XGBoost_Historical_Measured"
]

for filename in [
    "xgboost_future_forecasts.pkl",
    "xgboost_next_24_hours.csv"
]:

    if filename.endswith(".pkl"):
        data = pd.read_pickle(OUTPUT_DIR / filename)
    else:
        data = read_forecast_csv(filename)

    for model in xgb_models:

        add_forecast(model, data[model], filename)

# Check the validation-selected XGBoost forecast
selected_xgb = pd.read_pickle(
    OUTPUT_DIR / "xgboost_selected_future_forecast.pkl"
)

add_forecast(
    "XGBoost_Rolling",
    selected_xgb,
    "xgboost_selected_future_forecast.pkl"
)


# 5. Load Chronos point forecasts and quantile intervals
for filename in [
    "chronos_future_forecast.pkl",
    "chronos_next_24_hours.csv"
]:

    if filename.endswith(".pkl"):
        data = pd.read_pickle(OUTPUT_DIR / filename)
    else:
        data = read_forecast_csv(filename)

    add_forecast(
        "Chronos_Bolt_Small",
        data["Forecast_kW"],
        filename
    )

    add_interval(
        "Chronos_Bolt_Small",
        data,
        "Lower_80_kW",
        "Upper_80_kW",
        80,
        filename
    )


# 6. Check that all operational models are included
assert set(part8_future_forecasts.columns) == set(part8_models)

part8_future_forecasts = part8_future_forecasts[part8_models]

part8_future_forecasts.index.name = "Datetime"

assert part8_future_forecasts.shape == (24, 16)
assert np.isfinite(part8_future_forecasts.values).all()
assert (part8_future_forecasts >= 0).all().all()
assert len(part8_future_intervals) == 7

print("\nForecast availability")
print("Operational models:", len(part8_models))
print("Models with future forecasts:",
      part8_future_forecasts.shape[1])
print("Hourly point forecasts:",
      part8_future_forecasts.size)
print("Models with prediction intervals:",
      len(part8_future_intervals))

display(part8_future_forecasts.round(4))


# 7. Summarise each model's predicted demand
summary_rows = []

for model in part8_models:

    forecast = part8_future_forecasts[model]
    interval = part8_future_intervals.get(model)

    row = {
        "Model": model,
        "Model_Family":
            part8_comparison.loc[model, "Model_Family"],
        "Test_RMSE":
            part8_comparison.loc[model, "RMSE"],
        "Forecast_Hours": len(forecast),
        "Mean_Demand_kW": forecast.mean(),
        "Minimum_Demand_kW": forecast.min(),
        "Minimum_Time":
            forecast.idxmin() if forecast.nunique() > 1
            else pd.NaT,
        "Peak_Demand_kW": forecast.max(),
        "Peak_Time":
            forecast.idxmax() if forecast.nunique() > 1
            else pd.NaT,
        "Total_Energy_kWh": forecast.sum(),
        "Demand_Std_kW": forecast.std(),
        "Demand_Range_kW": forecast.max() - forecast.min(),
        "Negative_Forecasts": int((forecast < 0).sum()),
        "Interval_Available": interval is not None,
        "Nominal_Coverage_Pct": np.nan,
        "Mean_Interval_Width_kW": np.nan,
        "Negative_Lower_Bounds": np.nan
    }

    if interval is not None:

        row["Nominal_Coverage_Pct"] = (
            interval["Nominal_Coverage"].iloc[0]
        )

        row["Mean_Interval_Width_kW"] = (
            interval["Upper"] - interval["Lower"]
        ).mean()

        row["Negative_Lower_Bounds"] = int(
            (interval["Lower"] < 0).sum()
        )

    summary_rows.append(row)

    source_checks.append({
        "Model": model,
        "Source": part8_future_sources[model],
        "Observations": len(forecast),
        "Timestamp_Alignment": True,
        "Finite_Values": True,
        "Negative_Forecasts": int((forecast < 0).sum()),
        "Interval_Verified": interval is not None,
        "Status": "Verified"
    })

part8_future_summary = pd.DataFrame(
    summary_rows
).set_index("Model")

part8_future_source_audit = pd.DataFrame(source_checks)

part8_future_file_audit = pd.DataFrame(file_checks)

print("\nFuture demand summary:")
display(part8_future_summary.round(4))


# 8. Model availability and forecast disagreement
part8_future_availability = pd.DataFrame({
    "Model_Family": part8_future_summary["Model_Family"],
    "Future_Forecast_Available": True,
    "Prediction_Interval_Available":
        part8_future_summary["Interval_Available"],
    "Source": pd.Series(part8_future_sources)
})

part8_future_agreement = pd.DataFrame({
    "Mean_Forecast_kW":
        part8_future_forecasts.mean(axis=1),
    "Median_Forecast_kW":
        part8_future_forecasts.median(axis=1),
    "Minimum_Forecast_kW":
        part8_future_forecasts.min(axis=1),
    "Maximum_Forecast_kW":
        part8_future_forecasts.max(axis=1),
    "Forecast_Std_kW":
        part8_future_forecasts.std(axis=1)
})

part8_future_agreement["Forecast_Range_kW"] = (
    part8_future_agreement["Maximum_Forecast_kW"]
    - part8_future_agreement["Minimum_Forecast_kW"]
)

part8_future_pairwise_mae = pd.DataFrame(
    index=part8_models,
    columns=part8_models,
    dtype=float
)

for model_a in part8_models:
    for model_b in part8_models:

        part8_future_pairwise_mae.loc[model_a, model_b] = (
            part8_future_forecasts[model_a]
            - part8_future_forecasts[model_b]
        ).abs().mean()

np.testing.assert_allclose(
    part8_future_pairwise_mae.values,
    part8_future_pairwise_mae.values.T
)

largest_disagreement = (
    part8_future_agreement["Forecast_Range_kW"].idxmax()
)

print("\nForecast disagreement:")
print("Largest disagreement timestamp:", largest_disagreement)

print(
    "Largest hourly forecast range:",
    round(
        part8_future_agreement.loc[
            largest_disagreement, "Forecast_Range_kW"
        ], 4
    ),
    "kW"
)

display(part8_future_agreement.round(4))

representative_models = [
    "Weekly_Naive",
    "SARIMA",
    "SARIMAX",
    "SARIMA_AIC_Selected",
    "XGBoost_Lags",
    "XGBoost_Rolling",
    "Chronos_Bolt_Small"
]

part8_future_representatives = (
    part8_future_forecasts[representative_models].copy()
)


# 9. Save the consolidated results
csv_outputs = {
    "part8_future_forecasts.csv":
        part8_future_forecasts,
    "part8_future_summary.csv":
        part8_future_summary,
    "part8_future_model_availability.csv":
        part8_future_availability,
    "part8_future_model_agreement.csv":
        part8_future_agreement,
    "part8_future_pairwise_disagreement.csv":
        part8_future_pairwise_mae,
    "part8_future_representative_models.csv":
        part8_future_representatives,
    "part8_future_source_audit.csv":
        part8_future_source_audit,
    "part8_future_file_audit.csv":
        part8_future_file_audit
}

for filename, data in csv_outputs.items():

    data.to_csv(
        OUTPUT_DIR / filename,
        index=filename not in [
            "part8_future_source_audit.csv",
            "part8_future_file_audit.csv"
        ]
    )

part8_future_forecasts.to_pickle(
    OUTPUT_DIR / "part8_future_forecasts.pkl"
)

part8_future_summary.to_pickle(
    OUTPUT_DIR / "part8_future_summary.pkl"
)

pd.to_pickle(
    part8_future_intervals,
    OUTPUT_DIR / "part8_future_prediction_intervals.pkl"
)


# A small helper to keep figure formatting consistent
def format_time_axis(ax):

    ax.xaxis.set_major_locator(
        mdates.HourLocator(interval=4)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b\n%H:%M")
    )

    ax.set_ylabel("Electricity demand (kW)")
    ax.grid(alpha=0.2)


def save_figure(fig, filename):

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


# 10. Forecasts grouped by model family
families = [
    "Benchmark",
    "Statistical",
    "Feature-Based",
    "Foundation"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(17, 11),
    constrained_layout=True
)

for ax, family in zip(axes.flat, families):

    models = part8_future_summary.index[
        part8_future_summary["Model_Family"] == family
    ]

    for model in models:

        ax.plot(
            part8_future_index,
            part8_future_forecasts[model],
            linewidth=1.8,
            label=model_labels[model]
        )

    ax.set_title(family)
    format_time_axis(ax)
    ax.legend(fontsize=8)

fig.suptitle(
    "Next-24-Hour Forecasts by Model Family",
    fontsize=16
)

save_figure(
    fig,
    "part8_future_forecasts_by_family.png"
)


# 11. Compare representative models
fig, ax = plt.subplots(
    figsize=(16, 7),
    constrained_layout=True
)

for model in representative_models:

    ax.plot(
        part8_future_index,
        part8_future_forecasts[model],
        linewidth=2,
        label=model_labels[model]
    )

ax.set_title("Representative Next-24-Hour Forecasts")
format_time_axis(ax)
ax.legend(ncol=2)

save_figure(
    fig,
    "part8_future_representative_comparison.png"
)


# 12. Compare predicted energy and peak demand
fig, axes = plt.subplots(
    1, 2,
    figsize=(18, 9),
    constrained_layout=True
)

for ax, column, xlabel, title in [
    (
        axes[0],
        "Total_Energy_kWh",
        "Predicted energy (kWh)",
        "Total 24-hour energy"
    ),
    (
        axes[1],
        "Peak_Demand_kW",
        "Peak demand (kW)",
        "Maximum hourly demand"
    )
]:

    ordered = part8_future_summary.sort_values(column)

    colors = ordered["Model_Family"].map(family_colors)

    bars = ax.barh(
        [model_labels[m] for m in ordered.index],
        ordered[column],
        color=colors
    )

    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    ax.set_xlim(0, ordered[column].max() * 1.15)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Predicted Energy and Peak Demand Comparison",
    fontsize=16
)

save_figure(
    fig,
    "part8_future_energy_peak_comparison.png"
)


# 13. Visualise disagreement between models
fig, axes = plt.subplots(
    2, 1,
    figsize=(15, 9),
    constrained_layout=True
)

agreement = part8_future_agreement

axes[0].fill_between(
    part8_future_index,
    agreement["Minimum_Forecast_kW"],
    agreement["Maximum_Forecast_kW"],
    color="steelblue",
    alpha=0.18,
    label="Minimum–maximum model forecasts"
)

axes[0].plot(
    part8_future_index,
    agreement["Median_Forecast_kW"],
    color="navy",
    linewidth=2,
    label="Cross-model median"
)

axes[0].set_title("Spread of forecasts across models")
format_time_axis(axes[0])
axes[0].legend()

axes[1].plot(
    part8_future_index,
    agreement["Forecast_Range_kW"],
    color="darkorange",
    marker="o",
    label="Forecast range"
)

axes[1].plot(
    part8_future_index,
    agreement["Forecast_Std_kW"],
    color="steelblue",
    label="Forecast standard deviation"
)

axes[1].axvline(
    largest_disagreement,
    color="grey",
    linestyle="--"
)

axes[1].set_title("Hourly forecast disagreement")
format_time_axis(axes[1])
axes[1].set_ylabel("Disagreement (kW)")
axes[1].legend()

fig.suptitle(
    "Cross-Model Forecast Disagreement",
    fontsize=16
)

save_figure(
    fig,
    "part8_future_model_disagreement.png"
)


# 14. Pairwise forecast disagreement heatmap
fig, ax = plt.subplots(
    figsize=(15, 12),
    constrained_layout=True
)

matrix = part8_future_pairwise_mae.values

heatmap = ax.imshow(matrix, cmap="Blues")

labels = [model_labels[m] for m in part8_models]

ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))

ax.set_xticklabels(
    labels, rotation=60, ha="right", fontsize=9
)

ax.set_yticklabels(labels, fontsize=9)

for i in range(len(labels)):
    for j in range(len(labels)):

        ax.text(
            j, i,
            f"{matrix[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=7,
            color=(
                "white"
                if matrix[i, j] > matrix.max() * 0.6
                else "black"
            )
        )

fig.colorbar(
    heatmap, ax=ax,
    label="Mean absolute forecast difference (kW)"
)

ax.set_title("Pairwise Next-24-Hour Forecast Disagreement")

save_figure(
    fig,
    "part8_future_pairwise_disagreement.png"
)


# 15. Compare the seven native prediction intervals
interval_models = [
    model for model in part8_models
    if model in part8_future_intervals
]

fig, axes = plt.subplots(
    4, 2,
    figsize=(17, 15),
    constrained_layout=True
)

for ax, model in zip(axes.flat, interval_models):

    interval = part8_future_intervals[model]
    coverage = interval["Nominal_Coverage"].iloc[0]

    color = family_colors[
        part8_future_summary.loc[model, "Model_Family"]
    ]

    ax.fill_between(
        part8_future_index,
        interval["Lower"],
        interval["Upper"],
        color=color,
        alpha=0.20,
        label=f"{coverage:.0f}% prediction interval"
    )

    ax.plot(
        part8_future_index,
        interval["Forecast"],
        color=color,
        linewidth=2,
        label="Point forecast"
    )

    ax.axhline(
        0, color="grey",
        linestyle="--", linewidth=0.8
    )

    ax.set_title(model_labels[model])
    format_time_axis(ax)
    ax.legend(fontsize=8)

for ax in axes.flat[len(interval_models):]:
    ax.set_visible(False)

fig.suptitle(
    "Native Next-24-Hour Prediction Intervals",
    fontsize=17
)

save_figure(
    fig,
    "part8_future_prediction_intervals.png"
)


# 16. Final verification
print("\n" + "=" * 65)
print("FINAL FUTURE FORECAST SUMMARY")
print("=" * 65)

print("Operational models:", len(part8_models))
print("Models with future forecasts:",
      part8_future_forecasts.shape[1])
print("Forecast hours:", len(part8_future_forecasts))
print("Total hourly point forecasts:",
      part8_future_forecasts.size)
print("Models with prediction intervals:",
      len(part8_future_intervals))

print(
    "95% prediction intervals:",
    sum(
        data["Nominal_Coverage"].iloc[0] == 95
        for data in part8_future_intervals.values()
    )
)

print(
    "80% prediction intervals:",
    sum(
        data["Nominal_Coverage"].iloc[0] == 80
        for data in part8_future_intervals.values()
    )
)

print("Missing forecasts:",
      part8_future_forecasts.isna().sum().sum())

print("Negative forecasts:",
      (part8_future_forecasts < 0).sum().sum())

print("Timestamp alignment: Passed")
print("Duplicate source verification: Passed")
print("Model retraining: No")
print("Model selection changed: No")
print("Future actual observations available: No")
print("Original model forecast files modified: No")
print("Consolidated CSV files saved: 8")
print("Consolidated pickle files saved: 3")
print("Comparative figures saved: 6")

print(
    f"Execution time: "
    f"{time.perf_counter() - start_time:.2f} seconds"
)

print("\nSTEP 76.2J COMPLETED SUCCESSFULLY")

# ===== Notebook cell 251 (zero-based) =====
# Step 77.2: Computational efficiency and operational suitability

import pandas as pd
import numpy as np
from pathlib import Path
from IPython.display import display
import time

start_time = time.perf_counter()

# Use the centrally configured project directories
assert OUTPUT_DIR.is_dir(), "Project output directory not found."
assert MODEL_DIR.is_dir(), "Project model directory not found."

# Load the final model comparison
comparison = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_model_comparison.pkl"
)

assert len(comparison) == 16

print("=" * 75)
print("COMPUTATIONAL EFFICIENCY AND OPERATIONAL SUITABILITY")
print("=" * 75)

# Find computational records from earlier modelling stages
timing_records = []
timing_tables = {}

for file in sorted(OUTPUT_DIR.glob("*.csv")):

    if file.name.startswith("part8_"):
        continue

    try:
        table = pd.read_csv(file)
    except (ValueError, OSError):
        continue

    timing_columns = [
        col for col in table.columns
        if any(word in col.lower() for word in [
            "seconds", "minutes", "runtime",
            "elapsed", "duration", "computation_time"
        ])
    ]

    if not timing_columns:
        continue

    timing_tables[file.name] = table

    for col in timing_columns:
        values = pd.to_numeric(table[col], errors="coerce")

        timing_records.append({
            "Source_File": file.name,
            "Timing_Column": col,
            "Total_Rows": len(table),
            "Available_Values": values.notna().sum(),
            "Minimum": values.min(),
            "Maximum": values.max()
        })

timing_inventory = pd.DataFrame(timing_records)

print("\n1. AVAILABLE COMPUTATIONAL RECORDS")
print("-" * 75)

if not timing_inventory.empty:
    display(timing_inventory.round(4))
else:
    print("No saved timing records were identified.")

# Inspect the timing values alongside their original model identifiers
print("\n2. DETAILED TIMING RECORDS")
print("-" * 75)

for filename, table in timing_tables.items():

    timing_columns = timing_inventory.loc[
        timing_inventory["Source_File"] == filename,
        "Timing_Column"
    ].tolist()

    identifier_columns = [
        col for col in table.columns
        if col.lower() in [
            "model", "model_name", "specification",
            "context_length", "origin_number",
            "forecast_date", "selected", "eligible",
            "order", "seasonal_order", "device",
            "unnamed: 0"
        ]
    ]

    columns = list(dict.fromkeys(
        identifier_columns + timing_columns
    ))

    print(f"\nSource: {filename}")
    print(f"Records: {len(table)}")

    display(table[columns].head(20).round(4))

# Inspect saved model files without loading large fitted objects
print("\n3. SAVED MODEL FILES")
print("-" * 75)

model_files = []

for file in sorted(MODEL_DIR.glob("*")):

    if file.is_file() and file.suffix in [".pkl", ".json"]:

        model_files.append({
            "File": file.name,
            "Format": file.suffix,
            "File_Size_MB": file.stat().st_size / (1024 ** 2)
        })

model_file_inventory = pd.DataFrame(model_files)

if not model_file_inventory.empty:
    display(model_file_inventory.round(3))

# Describe practical requirements for each model
requirements = {
    "Mean": (
        "Very high", "Very low", "Historical demand",
        "Historical mean"
    ),
    "Naive": (
        "Very high", "Very low", "Latest observed demand",
        "Last observation"
    ),
    "Seasonal_Naive": (
        "Very high", "Very low", "Previous 24 hours",
        "Daily seasonal repetition"
    ),
    "Weekly_Naive": (
        "Very high", "Very low", "Previous 168 hours",
        "Weekly seasonal repetition"
    ),
    "Drift": (
        "Very high", "Very low", "Historical demand",
        "Linear historical trend"
    ),
    "SARIMA": (
        "High", "Moderate", "Historical demand",
        "Seasonal autoregressive model"
    ),
    "SARIMAX": (
        "High", "Moderate", "Historical demand and calendar",
        "Seasonal model with calendar regressors"
    ),
    "SARIMA_AIC_Selected": (
        "High", "Moderate", "Historical demand",
        "AIC-selected seasonal model"
    ),
    "SARIMA_Matched_90Day": (
        "High", "Moderate", "Historical demand",
        "Matched seasonal model"
    ),
    "SARIMAX_Calendar_90Day": (
        "High", "Moderate", "Historical demand and calendar",
        "Matched calendar regressors"
    ),
    "SARIMAX_Historical_90Day": (
        "High", "Moderate to high",
        "Demand, calendar and historical measurements",
        "Lagged measured regressors"
    ),
    "XGBoost_Calendar": (
        "Moderate", "Low", "Future calendar features",
        "Tree-based calendar regression"
    ),
    "XGBoost_Lags": (
        "Moderate", "Moderate", "Calendar and demand lags",
        "Tree-based lag regression"
    ),
    "XGBoost_Rolling": (
        "Moderate", "Moderate",
        "Calendar, demand lags and rolling statistics",
        "Tree-based rolling-feature regression"
    ),
    "XGBoost_Historical_Measured": (
        "Moderate", "Moderate to high",
        "Demand, calendar and historical measurements",
        "Tree-based measured-feature regression"
    ),
    "Chronos_Bolt_Small": (
        "Low", "Moderate", "512 historical demand observations",
        "Pretrained foundation model"
    )
}

# Load the verified future prediction intervals
future_intervals = pd.read_pickle(
    OUTPUT_DIR / "part8_future_prediction_intervals.pkl"
)

operational_records = []

for model, row in comparison.iterrows():

    interpretability, complexity, inputs, method = requirements[model]

    operational_records.append({
        "Model": model,
        "Model_Family": row["Model_Family"],
        "Test_RMSE": row["RMSE"],
        "Test_MAE": row["MAE"],
        "Interpretability": interpretability,
        "Deployment_Complexity": complexity,
        "Required_Inputs": inputs,
        "Forecasting_Method": method,
        "Native_Future_Interval_Available": model in future_intervals,
        "Operational": True
    })

part8_operational_suitability = (
    pd.DataFrame(operational_records)
    .set_index("Model")
    .sort_values("Test_RMSE")
)

assert len(part8_operational_suitability) == 16

print("\n4. OPERATIONAL SUITABILITY COMPARISON")
print("-" * 75)

display(part8_operational_suitability.round(4))

# Save the inventories and qualitative comparison
timing_inventory.to_csv(
    OUTPUT_DIR / "part8_computational_timing_inventory.csv",
    index=False
)

model_file_inventory.to_csv(
    OUTPUT_DIR / "part8_model_file_inventory.csv",
    index=False
)

part8_operational_suitability.to_csv(
    OUTPUT_DIR / "part8_operational_suitability.csv"
)

# Final checks
print("\n" + "=" * 75)
print("COMPUTATIONAL AND OPERATIONAL AUDIT SUMMARY")
print("=" * 75)

print(f"Operational models: {len(part8_operational_suitability)}")
print(f"Model families: {comparison['Model_Family'].nunique()}")
print(f"Timing source files: {len(timing_tables)}")
print(f"Timing records identified: {len(timing_inventory)}")
print(f"Saved model files inspected: {len(model_file_inventory)}")

print(
    "Models with native future intervals:",
    part8_operational_suitability[
        "Native_Future_Interval_Available"
    ].sum()
)

print("Interpretability ratings: Qualitative")
print("Deployment complexity ratings: Qualitative")
print("Missing execution times estimated: NO")
print("Model retraining: NO")
print("Model selection changed: NO")
print("Original model files modified: NO")
print("Original forecasts modified: NO")
print("New CSV files saved: 3")
print(f"Execution time: {time.perf_counter() - start_time:.2f} seconds")

print("=" * 75)
print("STEP 77.2 COMPLETED")
print("=" * 75)

# ===== Notebook cell 254 (zero-based) =====
# Step 78.2: Final model evaluation and selection

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from pathlib import Path
from IPython.display import display

start_time = time.perf_counter()

# Use the shared project directories
assert DATA_DIR.is_dir(), "Data directory not found."
assert OUTPUT_DIR.is_dir(), "Output directory not found."

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load the results from the previous sections
comparison = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_model_comparison.pkl"
)

forecasts = pd.read_pickle(
    OUTPUT_DIR / "part8_operational_forecasts.pkl"
)

future_summary = pd.read_pickle(
    OUTPUT_DIR / "part8_future_summary.pkl"
)

suitability = pd.read_csv(
    OUTPUT_DIR / "part8_operational_suitability.csv",
    index_col="Model"
)

interval_summary = pd.read_csv(
    OUTPUT_DIR / "part8_interval_summary.csv",
    index_col="Model"
)

train = pd.read_pickle(DATA_DIR / "train_clean.pkl")

if isinstance(train, pd.DataFrame):
    train = train["Global_active_power"]

models = comparison.index.tolist()

assert len(models) == 16
assert len(forecasts) == 336
assert set(models).issubset(forecasts.columns)
assert set(models) == set(future_summary.index)
assert set(models) == set(suitability.index)

actual = forecasts["Actual"]

print("FINAL MODEL EVALUATION")
print("-" * 65)

# Identify the strongest benchmark
benchmarks = comparison[
    comparison["Model_Family"] == "Benchmark"
]

best_benchmark = benchmarks["RMSE"].idxmin()
benchmark_rmse = benchmarks.loc[best_benchmark, "RMSE"]

best_model = comparison["RMSE"].idxmin()

print("Strongest benchmark:", best_benchmark)
print("Lowest test RMSE:", best_model)

# Start with the common accuracy metrics
final_evaluation = comparison[[
    "Model_Family",
    "MAE",
    "RMSE",
    "MAPE (%)",
    "sMAPE (%)"
]].copy()

final_evaluation["RMSE_Rank"] = (
    final_evaluation["RMSE"]
    .rank(method="min")
    .astype(int)
)

final_evaluation["RMSE_Improvement_vs_Benchmark_Pct"] = (
    (benchmark_rmse - final_evaluation["RMSE"])
    / benchmark_rmse * 100
)

# Evaluate peak and non-peak demand separately
peak_threshold = train.quantile(0.90)

peak_hours = actual >= peak_threshold
non_peak_hours = ~peak_hours

print(f"\nPeak demand threshold: {peak_threshold:.4f} kW")
print("Peak demand observations:", peak_hours.sum())
print("Non-peak observations:", non_peak_hours.sum())

for model in models:

    errors = actual - forecasts[model]

    final_evaluation.loc[model, "Mean_Error_kW"] = errors.mean()

    final_evaluation.loc[model, "Peak_RMSE"] = np.sqrt(
        (errors[peak_hours] ** 2).mean()
    )

    final_evaluation.loc[model, "Non_Peak_RMSE"] = np.sqrt(
        (errors[non_peak_hours] ** 2).mean()
    )

    final_evaluation.loc[model, "Peak_Underestimation_Pct"] = (
        errors[peak_hours].mean()
        / actual[peak_hours].mean() * 100
    )

# Add the verified test prediction interval results
interval_columns = [
    "Nominal_Coverage_Pct",
    "Empirical_Coverage_Pct",
    "Mean_Interval_Width_kW",
    "Mean_Interval_Score"
]

final_evaluation = final_evaluation.join(
    interval_summary[interval_columns]
)

final_evaluation["Test_Interval_Evaluated"] = (
    final_evaluation["Empirical_Coverage_Pct"].notna()
)

# Include future forecast and deployment information
final_evaluation["Future_Energy_kWh"] = (
    future_summary["Total_Energy_kWh"]
)

final_evaluation["Future_Peak_kW"] = (
    future_summary["Peak_Demand_kW"]
)

final_evaluation["Future_Interval_Available"] = (
    future_summary["Interval_Available"]
)

final_evaluation["Interpretability"] = (
    suitability["Interpretability"]
)

final_evaluation["Deployment_Complexity"] = (
    suitability["Deployment_Complexity"]
)

final_evaluation["Required_Inputs"] = (
    suitability["Required_Inputs"]
)

# Preserve the original model selection decisions
selection_notes = {
    "Weekly_Naive": "Strongest benchmark on test data",
    "SARIMA": "Selected using rolling validation",
    "SARIMA_AIC_Selected": "Selected using estimation AIC",
    "SARIMA_Matched_90Day": "Matched statistical comparison",
    "XGBoost_Rolling": "Selected using rolling validation",
    "XGBoost_Lags": "Best XGBoost model on test data",
    "Chronos_Bolt_Small": "Context selected using rolling validation"
}

final_evaluation["Selection_Basis"] = [
    selection_notes.get(model, "Comparative model")
    for model in final_evaluation.index
]

final_evaluation = final_evaluation.sort_values("RMSE")

print("\n1. FINAL ACCURACY COMPARISON")

display(final_evaluation[[
    "Model_Family",
    "MAE",
    "RMSE",
    "MAPE (%)",
    "sMAPE (%)",
    "RMSE_Rank",
    "RMSE_Improvement_vs_Benchmark_Pct"
]].round(4))

print("\n2. PEAK AND NON-PEAK PERFORMANCE")

display(final_evaluation[[
    "RMSE",
    "Mean_Error_kW",
    "Peak_RMSE",
    "Non_Peak_RMSE",
    "Peak_Underestimation_Pct"
]].round(4))

print("\n3. UNCERTAINTY AND FUTURE FORECASTS")

display(final_evaluation[[
    "Nominal_Coverage_Pct",
    "Empirical_Coverage_Pct",
    "Mean_Interval_Width_kW",
    "Mean_Interval_Score",
    "Future_Energy_kWh",
    "Future_Peak_kW",
    "Future_Interval_Available"
]].round(4))

print("\n4. OPERATIONAL SUITABILITY")

display(final_evaluation[[
    "Interpretability",
    "Deployment_Complexity",
    "Required_Inputs",
    "Selection_Basis"
]])

# Identify the strongest model in each family
family_winners = []

for family, group in final_evaluation.groupby("Model_Family"):

    winner = group["RMSE"].idxmin()

    family_winners.append({
        "Model_Family": family,
        "Best_Test_Model": winner,
        "MAE": group.loc[winner, "MAE"],
        "RMSE": group.loc[winner, "RMSE"],
        "Improvement_vs_Benchmark_Pct": group.loc[
            winner, "RMSE_Improvement_vs_Benchmark_Pct"
        ]
    })

final_family_winners = pd.DataFrame(
    family_winners
).set_index("Model_Family").sort_values("RMSE")

print("\n5. BEST-PERFORMING MODEL IN EACH FAMILY")

display(final_family_winners.round(4))

# Identify models suited to different forecasting objectives
best_statistical = final_family_winners.loc[
    "Statistical", "Best_Test_Model"
]

best_xgboost = final_family_winners.loc[
    "Feature-Based", "Best_Test_Model"
]

best_peak_model = final_evaluation["Peak_RMSE"].idxmin()
best_non_peak_model = final_evaluation["Non_Peak_RMSE"].idxmin()

# Compare interval scores only at the same nominal level
interval_95 = final_evaluation[
    final_evaluation["Nominal_Coverage_Pct"] == 95
]

best_interval_model = interval_95[
    "Mean_Interval_Score"
].idxmin()

recommendations = pd.DataFrame([
    {
        "Objective": "Lowest overall test RMSE",
        "Model": best_model,
        "Metric": "RMSE",
        "Value": final_evaluation.loc[best_model, "RMSE"]
    },
    {
        "Objective": "Strongest simple benchmark",
        "Model": best_benchmark,
        "Metric": "RMSE",
        "Value": benchmark_rmse
    },
    {
        "Objective": "Best statistical model on test data",
        "Model": best_statistical,
        "Metric": "RMSE",
        "Value": final_evaluation.loc[best_statistical, "RMSE"]
    },
    {
        "Objective": "Best feature-based model on test data",
        "Model": best_xgboost,
        "Metric": "RMSE",
        "Value": final_evaluation.loc[best_xgboost, "RMSE"]
    },
    {
        "Objective": "Validation-selected XGBoost",
        "Model": "XGBoost_Rolling",
        "Metric": "RMSE",
        "Value": final_evaluation.loc["XGBoost_Rolling", "RMSE"]
    },
    {
        "Objective": "Best peak demand performance",
        "Model": best_peak_model,
        "Metric": "Peak RMSE",
        "Value": final_evaluation.loc[best_peak_model, "Peak_RMSE"]
    },
    {
        "Objective": "Best non-peak performance",
        "Model": best_non_peak_model,
        "Metric": "Non-peak RMSE",
        "Value": final_evaluation.loc[
            best_non_peak_model, "Non_Peak_RMSE"
        ]
    },
    {
        "Objective": "Best evaluated 95% prediction interval",
        "Model": best_interval_model,
        "Metric": "Mean interval score",
        "Value": final_evaluation.loc[
            best_interval_model, "Mean_Interval_Score"
        ]
    }
])

print("\n6. MODEL RECOMMENDATIONS BY OBJECTIVE")

display(recommendations.round(4))

# Compare Chronos with the strongest statistical alternative
chronos_rmse = final_evaluation.loc[
    "Chronos_Bolt_Small", "RMSE"
]

statistical_rmse = final_evaluation.loc[
    best_statistical, "RMSE"
]

relative_improvement = (
    (statistical_rmse - chronos_rmse)
    / statistical_rmse * 100
)

print("\nChronos vs strongest statistical model:")
print(f"Chronos RMSE: {chronos_rmse:.6f} kW")
print(f"{best_statistical} RMSE: {statistical_rmse:.6f} kW")
print(f"Relative RMSE improvement: {relative_improvement:.4f}%")

# Locate the earlier statistical significance results
print("\n7. STATISTICAL SIGNIFICANCE RECORDS")

significance_files = [
    file for file in sorted(OUTPUT_DIR.glob("part8_*.csv"))
    if any(word in file.name.lower() for word in [
        "bootstrap", "significance", "statistical_test"
    ])
]

for file in significance_files:

    print("\nSource:", file.name)

    significance_results = pd.read_csv(file)

    display(significance_results.round(4))

if not significance_files:
    print("Review the statistical significance results from Step 74.")

print(
    "\nA lower test RMSE alone does not establish "
    "statistically significant superiority."
)

# Use consistent colours for the four model families
family_colors = {
    "Benchmark": "grey",
    "Statistical": "steelblue",
    "Feature-Based": "darkorange",
    "Foundation": "seagreen"
}

labels = {
    "Seasonal_Naive": "Daily Seasonal Naive",
    "Weekly_Naive": "Weekly Naive",
    "SARIMA_AIC_Selected": "AIC-Selected SARIMA",
    "SARIMA_Matched_90Day": "Matched SARIMA",
    "SARIMAX_Calendar_90Day": "Matched Calendar SARIMAX",
    "SARIMAX_Historical_90Day": "Historical SARIMAX",
    "XGBoost_Historical_Measured": "XGBoost Historical",
    "Chronos_Bolt_Small": "Chronos-Bolt Small"
}

# Figure 1: Overall and peak demand accuracy
fig, axes = plt.subplots(
    1, 2, figsize=(18, 9),
    constrained_layout=True
)

for ax, metric, title in [
    (axes[0], "RMSE", "Overall Test Accuracy"),
    (axes[1], "Peak_RMSE", "Peak Demand Accuracy")
]:

    ordered = final_evaluation.sort_values(
        metric, ascending=False
    )

    names = [
        labels.get(model, model.replace("_", " "))
        for model in ordered.index
    ]

    bars = ax.barh(
        names,
        ordered[metric],
        color=ordered["Model_Family"].map(family_colors)
    )

    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlim(0, ordered[metric].max() * 1.15)
    ax.set_xlabel("RMSE (kW)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)

fig.suptitle("Final Forecast Accuracy Comparison", fontsize=16)

fig.savefig(
    FIGURE_DIR / "part8_final_accuracy_comparison.png",
    dpi=300, bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Figure 2: Overall accuracy versus peak demand accuracy
fig, ax = plt.subplots(figsize=(12, 8))

for family, group in final_evaluation.groupby("Model_Family"):

    ax.scatter(
        group["RMSE"],
        group["Peak_RMSE"],
        color=family_colors[family],
        s=85,
        alpha=0.85,
        label=family
    )

highlight_models = list(dict.fromkeys([
    best_model,
    best_statistical,
    best_peak_model,
    best_xgboost,
    best_benchmark,
    "XGBoost_Rolling"
]))

for model in highlight_models:

    row = final_evaluation.loc[model]

    ax.annotate(
        labels.get(model, model.replace("_", " ")),
        (row["RMSE"], row["Peak_RMSE"]),
        xytext=(6, 7),
        textcoords="offset points",
        fontsize=9
    )

ax.set_xlabel("Overall test RMSE (kW)")
ax.set_ylabel("Peak demand RMSE (kW)")
ax.set_title("Overall Accuracy and Peak Demand Trade-off")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "part8_final_accuracy_tradeoff.png",
    dpi=300, bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Save the final evaluation tables
part8_final_evaluation = final_evaluation.copy()
part8_final_recommendations = recommendations.copy()

final_evaluation.to_csv(
    OUTPUT_DIR / "part8_final_model_evaluation.csv"
)

final_family_winners.to_csv(
    OUTPUT_DIR / "part8_final_family_winners.csv"
)

recommendations.to_csv(
    OUTPUT_DIR / "part8_final_model_recommendations.csv",
    index=False
)

final_evaluation.to_pickle(
    OUTPUT_DIR / "part8_final_model_evaluation.pkl"
)

# Final integrity checks
assert len(final_evaluation) == 16

assert np.isfinite(final_evaluation[[
    "MAE", "RMSE", "MAPE (%)", "sMAPE (%)",
    "Peak_RMSE", "Non_Peak_RMSE"
]].values).all()

print("\n" + "=" * 65)
print("FINAL MODEL EVALUATION SUMMARY")
print("=" * 65)

print("Operational models:", len(final_evaluation))
print("Model families:", final_evaluation["Model_Family"].nunique())
print("Test observations per model:", len(actual))
print("Strongest benchmark:", best_benchmark)
print("Best overall test model:", best_model)
print("Best statistical model:", best_statistical)
print("Best feature-based test model:", best_xgboost)
print("Best peak demand model:", best_peak_model)
print("Best non-peak model:", best_non_peak_model)
print("Best evaluated 95% interval model:", best_interval_model)

print("Arbitrary weighted scores used: No")
print("Different nominal interval levels ranked together: No")
print("Model retraining: No")
print("Original validation selections changed: No")
print("Original forecasts modified: No")
print("CSV files saved: 3")
print("Pickle files saved: 1")
print("Figures saved: 2")
print(f"Execution time: {time.perf_counter() - start_time:.2f} seconds")

print("\nSTEP 78.2 COMPLETED SUCCESSFULLY")

# ===== Notebook cell 257 (zero-based) =====
# Step 79.1: Check the original EDA and training boundaries

import pandas as pd
from pathlib import Path

# Use the centrally configured project directory
assert DATA_DIR.is_dir(), "Project data directory not found."

# Load the saved datasets
hourly_data = pd.read_pickle(DATA_DIR / "hourly_dataset.pkl")
training_data = pd.read_pickle(DATA_DIR / "train_clean.pkl")
testing_data = pd.read_pickle(DATA_DIR / "test_dataset.pkl")

# Reproduce the original EDA split
original_eda = hourly_data.iloc[:-336].copy()

# Restrict EDA to the actual training period
corrected_eda = hourly_data.loc[
    hourly_data.index < testing_data.index.min()
].copy()

original_overlap = original_eda.index.intersection(
    testing_data.index
)

corrected_overlap = corrected_eda.index.intersection(
    testing_data.index
)

# Compare the original and corrected boundaries
eda_boundary_comparison = pd.DataFrame({
    "Original EDA": {
        "Observations": len(original_eda),
        "Start": original_eda.index.min(),
        "End": original_eda.index.max(),
        "Test overlap (hours)": len(original_overlap)
    },
    "Corrected EDA": {
        "Observations": len(corrected_eda),
        "Start": corrected_eda.index.min(),
        "End": corrected_eda.index.max(),
        "Test overlap (hours)": len(corrected_overlap)
    },
    "Actual Training": {
        "Observations": len(training_data),
        "Start": training_data.index.min(),
        "End": training_data.index.max(),
        "Test overlap (hours)": len(
            training_data.index.intersection(testing_data.index)
        )
    }
})

print("EDA BOUNDARY COMPARISON")
display(eda_boundary_comparison)

print("\nTEST PERIOD")
print("Start:", testing_data.index.min())
print("End:", testing_data.index.max())
print("Observations:", len(testing_data))

print("\nREMOVED OBSERVATIONS")
removed_hours = original_eda.index.difference(
    corrected_eda.index
)

print("Hours removed:", len(removed_hours))
print("First removed hour:", removed_hours.min())
print("Last removed hour:", removed_hours.max())

# Confirm that the corrected EDA matches the training period
assert corrected_eda.index.equals(training_data.index)
assert len(corrected_overlap) == 0
assert len(testing_data) == 336

print("\nFINAL CHECKS")
print("Corrected EDA matches training timestamps: YES")
print("Test-period overlap: NONE")
print("Original datasets modified: NO")
print("Existing forecasts modified: NO")
print("Model retraining: NO")

print("\nSTEP 79.1 COMPLETED SUCCESSFULLY")
