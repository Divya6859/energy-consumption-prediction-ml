# AI-Driven Energy Consumption Prediction for Smart and Sustainable Computing

## Overview

This project explores machine learning approaches for household electricity consumption analysis, energy estimation and short-term forecasting.

Using historical electrical measurements, the project develops and evaluates three regression models: Linear Regression, Random Forest and Gradient Boosting.

The notebook includes data preprocessing, hourly aggregation, temporal feature engineering, chronological validation, feature ablation, forecasting baselines and computational profiling.

## Problem Statement

Understanding and predicting electricity consumption can support energy monitoring and more informed resource-management decisions.

The objective is to analyse historical electrical measurements, estimate global active power and investigate whether machine learning models can predict energy consumption one hour ahead.

## Dataset

**Individual Household Electric Power Consumption Dataset**

Source: UCI Machine Learning Repository  
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

The dataset contains household electrical measurements recorded at one-minute intervals.

The project uses seven electrical measurements:

- Global Active Power
- Global Reactive Power
- Voltage
- Global Intensity
- Sub Metering 1
- Sub Metering 2
- Sub Metering 3

The minute-level data is cleaned and aggregated into hourly observations.

## Methodology

### 1. Data Collection and Preprocessing

- Downloaded the dataset using the Kaggle API.
- Inspected data types, missing values and duplicates.
- Removed records with incomplete electrical measurements.
- Constructed a chronological datetime index.
- Aggregated minute-level measurements into hourly averages.

### 2. Temporal Feature Engineering

Extracted the following temporal features:

- Hour
- Day
- Month

### 3. Same-Hour Energy Estimation

The first experiment estimates Global Active Power using nine predictors:

- Global Reactive Power
- Voltage
- Global Intensity
- Sub Metering 1
- Sub Metering 2
- Sub Metering 3
- Hour
- Day
- Month

A chronological 80:20 training-test split is used.

### 4. Regression Models

Three models are developed and compared:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

### 5. Time-Series Cross-Validation

A five-fold expanding-window TimeSeriesSplit is applied to the training data to evaluate model consistency across different time periods.

### 6. Feature Ablation Analysis

The experiments compare four feature configurations:

- All nine predictors.
- Without Global Intensity.
- Without Voltage.
- Without both Global Intensity and Voltage.

This helps investigate how individual electrical measurements influence prediction performance.

### 7. One-Hour-Ahead Forecasting

A separate forecasting experiment predicts Global Active Power at hour t+1 using measurements available at hour t.

The three regression models are evaluated against two forecasting baselines:

- Persistence
- Seasonal Naive (24-hour lag)

All five methods are compared using the same 6,763 target timestamps.

### 8. Computational Profiling

The notebook also measures:

- Training time
- Inference time
- Inference latency per sample
- Model storage size
- Peak memory usage

## Results

### Same-Hour Estimation — Chronological Test Set

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.013338 | 0.020513 | 0.999239 |
| Random Forest | 0.012707 | 0.020876 | 0.999212 |
| Gradient Boosting | 0.013740 | 0.021259 | 0.999183 |

Random Forest achieved the lowest MAE in the same-hour estimation experiment.

**Important:** This experiment includes Global Intensity as an input feature, which is strongly correlated with Global Active Power. The feature-ablation experiment investigates this dependence.

### One-Hour-Ahead Forecasting — Fair Baseline Comparison

| Method | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.402514 | 0.545102 | 0.464392 |
| Random Forest | 0.339241 | 0.484648 | 0.576607 |
| Gradient Boosting | 0.339510 | 0.477410 | 0.589157 |
| Persistence | 0.397404 | 0.603176 | 0.344188 |
| Seasonal Naive | 0.534545 | 0.789711 | -0.124159 |

Gradient Boosting achieved the highest R² and lowest RMSE among the five methods in the common forecasting comparison.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Linear Regression
- Random Forest
- Gradient Boosting
- TimeSeriesSplit
- MAE, RMSE and R²
- Joblib
- Pickle

## Visualisations and Analysis

The notebook generates:

- Research workflow diagram
- Pearson correlation heatmap
- Model metric comparison
- Actual versus predicted energy consumption plots
- Feature importance visualisation
- Forecasting comparison plots

## Interactive Prediction

The notebook includes a real-time prediction interface that allows users to select a trained regression model and enter electrical and temporal measurements to estimate Global Active Power.

The trained models can also be saved and loaded using Joblib.

## Repository Contents

- `_AI_Driven_Energy_Consumption_Prediction_for_Smart_and_Sustainable_Computing_(Acctdppr).ipynb` — Original implementation and experiments.

## How to Run

The notebook was developed in Google Colab.

1. Open the notebook in Google Colab.
2. Install the required Python libraries.
3. Configure Kaggle API authentication.
4. Download the household electricity consumption dataset.
5. Run the notebook cells in sequence.
6. Review the model evaluation, feature ablation, forecasting and profiling results.
