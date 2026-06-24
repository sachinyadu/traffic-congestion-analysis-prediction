# Traffic Congestion Analysis & Prediction

End-to-end data science project analyzing urban traffic congestion across four junctions, identifying peak-hour patterns and the influence of weather/holidays/events, and building a machine learning pipeline to forecast hourly vehicle counts — with a bonus business analysis of how congestion impacts Uber's dynamic pricing.

**Author:** Sachin Yaduvanshi

---

## 📌 Project Overview

Urban traffic congestion costs commuters time, increases fuel waste and pollution, and complicates ride-hailing economics. This project works through the full data science lifecycle:

1. **Data Engineering** — merge traffic sensor data with weather, holiday, and event data
2. **Feature Engineering** — temporal features, lag features, rolling statistics
3. **Exploratory Visualization** — peak-hour identification, seasonal patterns, correlation analysis
4. **Predictive Modeling** — Gradient Boosting, ARIMA, LSTM, and a stacked ensemble
5. **Model Refinement** — error diagnostics, bias-variance analysis, feature refinement
6. **Business Application** — translating congestion patterns into Uber surge-pricing implications

## 🎯 Objectives

- Identify peak traffic hours across four road junctions
- Quantify how weather, holidays, and events affect congestion
- Build and benchmark multiple forecasting models for hourly vehicle counts
- Recommend operational strategies for traffic and fleet management

## 🗂️ Repository Structure

```
traffic-congestion-analysis-prediction/
├── README.md
├── requirements.txt
├── notebooks/
│   └── Traffic_Congestion_Analysis_and_Prediction.ipynb
├── data/
│   ├── raw/
│   │   ├── Dataset_Uber_Traffic.csv        # raw hourly vehicle counts, 4 junctions
│   │   ├── holiday_data.csv                # public holiday calendar
│   │   └── open-meteo.csv                  # historical weather data
│   └── processed/
│       └── final_processed_traffic_data.csv # cleaned + feature-engineered dataset
└── reports/
    ├── Data_Visualisation_Analysis_Report.pdf
    ├── Model_Evaluation_and_Refinement_Report.pdf
    └── Uber_Fare_Pricing_Impact_Report.pdf
```

## 📊 Dataset

| Field | Description |
|---|---|
| `DateTime` | Timestamp of observation |
| `Junction` | Junction ID (1–4) |
| `Vehicles` | Vehicle count for that hour |
| `temperature_2m`, `rain`, `snowfall`, `wind_speed_10m`, `relative_humidity_2m`, `precipitation` | Weather features (Open-Meteo) |
| `is_holiday`, `holiday_name`, `is_weekend` | Calendar context |
| `Event_flag`, `Event_type` | Local event indicators |
| `Hour`, `Day_of_Week`, `Month`, `Day_Name` | Engineered temporal features |
| `Lag_1_Hour`, `Lag_24_Hour` | Engineered lag features |
| `Rolling_3h_Mean`, `Rolling_24h_Std` | Engineered rolling statistics |

~48,000 hourly records across 4 junctions, Nov 2015 onward.

## 🔬 Methodology

**1. Data Preparation** — null/duplicate handling, datetime parsing, hourly aggregation, MinMax/Standard scaling.

**2. Feature Engineering** — temporal features (hour, day, month), lag features (1hr, 24hr), weekend/event flags, and rolling statistics (3hr mean, 24hr std) added during refinement to address peak-hour error.

**3. Feature Selection** — Pearson correlation analysis + Random Forest importance ranking. `Lag_1_Hour` and `Lag_24_Hour` dominate predictive power.

**4. Visualization & Pattern Analysis** — peak-hour detection via smoothed rolling averages, polar clock charts, junction×hour and weekday×weekend heatmaps, regression-based quantification of external factors (weekend status and events suppress traffic; holidays and temperature increase it).

**5. Modeling** — strict temporal train/validation split (no shuffling, to avoid leakage):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Gradient Boosting (default) | ~2.1 | ~3.4 | ~0.89 |
| Gradient Boosting (tuned) | ~1.8 | ~3.0 | ~0.91 |
| ARIMA(2,1,2) baseline | ~4.5 | ~6.2 | ~0.61 |
| LSTM (64→32 units) | ~2.0 | ~3.2 | ~0.90 |
| **Stacking Ensemble (ExtraTrees + GBR → Ridge)** | **~1.7** | **~2.8** | **~0.93** |

**6. Refinement** — hyperparameter tuning via `RandomizedSearchCV`, residual diagnostics, `TimeSeriesSplit` cross-validation (5 folds), learning curves for bias-variance check, and error analysis by hour/junction that motivated the rolling-feature additions.

## 🔑 Key Findings

- Morning congestion peaks 8–10 AM; evening peaks 5–8 PM
- Weekdays see significantly higher traffic than weekends
- Rainfall and special events measurably suppress traffic speed/increase congestion
- The stacking ensemble outperforms all individual models; tuned GBR is the best single-model trade-off between accuracy and inference speed

## 🛠️ Tech Stack

- **Data:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Modeling:** scikit-learn (Gradient Boosting, Random Forest, Extra Trees, Ridge, Stacking), statsmodels (ARIMA), TensorFlow/Keras (LSTM)
- **Stats:** scipy

## ▶️ How to Run

```bash
git clone https://github.com/<your-username>/traffic-congestion-analysis-prediction.git
cd traffic-congestion-analysis-prediction
pip install -r requirements.txt
jupyter notebook notebooks/Traffic_Congestion_Analysis_and_Prediction.ipynb
```

## 📄 Reports

- **`Data_Visualisation_Analysis_Report.pdf`** — full visualization walkthrough with figures
- **`Model_Evaluation_and_Refinement_Report.pdf`** — modeling methodology, metrics, and refinement process
- **`Uber_Fare_Pricing_Impact_Report.pdf`** — applied business analysis connecting congestion patterns to ride-hailing surge pricing

## 🔮 Future Work

- Incorporate spatial features (distance to city center, road classification)
- Evaluate transformer-based sequence models on longer input windows (48–168 hrs)
- Subgroup evaluation under adverse weather conditions
- Real-time deployment with quarterly retraining
