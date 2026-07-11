# Week 2 — Steel Industry Energy Consumption: EDA, Feature Engineering & Baseline Modeling

**Internship:** ITSimplera Solutions — AI/ML Internship, Task 02
**Author:** Alina Bukhari

This project analyzes real 15-minute-interval electricity consumption data from a steel manufacturing
plant, engineers new features, and trains/evaluates baseline regression models to predict energy usage.

## 1. Project Overview

The project is split into two notebooks:

| Notebook                      | Purpose                                                                                   |
| ----------------------------- | ----------------------------------------------------------------------------------------- |
| `week2_eda.ipynb`             | Deep exploratory data analysis, data-quality fixes, and feature engineering               |
| `week2_baseline_models.ipynb` | Encoding, train/test split, training 4 regression models, evaluation, and model selection |

**Target variable:** `Usage_kWh` — electricity usage per 15-minute interval.

## 2. Dataset Information

- **Name:** Steel Industry Energy Consumption Dataset
- **Source:** UCI Machine Learning Repository (dataset ID 851), collected from DAEWOO Steel Co. Ltd,
  Gwangyang, South Korea.
- **Size:** 35,040 rows × 11 original columns — one full year (2018) of readings at a 15-minute interval
  (365 days × 96 intervals/day).
- **File used:** `data/Steel_industry_data.csv`

| Column                                 | Description                                              |
| -------------------------------------- | -------------------------------------------------------- |
| `date`                                 | Timestamp of the reading (`DD/MM/YYYY HH:MM`)            |
| `Usage_kWh`                            | Industry energy consumption (target variable)            |
| `Lagging_Current_Reactive.Power_kVarh` | Lagging reactive power                                   |
| `Leading_Current_Reactive_Power_kVarh` | Leading reactive power                                   |
| `CO2(tCO2)`                            | CO₂ emissions                                            |
| `Lagging_Current_Power_Factor`         | Lagging power factor (%)                                 |
| `Leading_Current_Power_Factor`         | Leading power factor (%)                                 |
| `NSM`                                  | Number of Seconds from Midnight (time of day in seconds) |
| `WeekStatus`                           | Weekday / Weekend                                        |
| `Day_of_week`                          | Day name                                                 |
| `Load_Type`                            | Light_Load / Medium_Load / Maximum_Load                  |

## 3. Environment Setup

This project was built and run in **Google Colab** with the dataset stored in Google Drive.

```bash
# If running locally instead of Colab:
git clone <this-repo-url>
cd <repo-folder>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

If running in Colab, mount Drive and point `dataset_path` to wherever `Steel_industry_data.csv` is
stored (see the first code cells of `week2_eda.ipynb`).

Run `week2_eda.ipynb` first — it saves an engineered dataset (`Steel_industry_data_engineered.csv`)
that `week2_baseline_models.ipynb` loads directly, so run them in that order.

## 4. Feature Engineering Steps

1. **Data quality check on `date`:** the column was stored as text in **EU date format**
   (`DD/MM/YYYY HH:MM`), which pandas does not assume by default (it expects US format,
   `MM/DD/YYYY`, unless told otherwise). Fixed with `pd.to_datetime(df['date'], dayfirst=True)`.
   The fix was verified two ways: regenerating `Day_of_week` from the parsed dates and comparing
   it to the existing `Day_of_week` column, and regenerating `WeekStatus` the same way — both
   checks returned `True` for every row, confirming the parsed dates are correct and the dataset
   has no hidden day/month ambiguity issues.
2. **Datetime features extracted:** `hour`, `month`, `day_of_week_num` (0–6, Monday=0),
   `is_weekend` (0/1). (`year` and `week_of_year` were also extracted during exploration but
   dropped afterward since they don't add useful signal for a single-year dataset.)
3. **`Power_Factor_Ratio`** = `Leading_Current_Power_Factor` / `Lagging_Current_Power_Factor`.
   One row has `Lagging_Current_Power_Factor == 0` (the plant was fully idle at that timestamp —
   `Usage_kWh` was also 0 there), which produces a `0/0` → `NaN`. This was filled with `0`, since
   an idle, non-operational state has no meaningful power-factor imbalance to report.
4. **`High_Load`** — binary flag: `1` if `Usage_kWh` is above the 75th percentile (51.24 kWh), else `0`.
   Used only for EDA segmentation — **dropped before modeling** in Part 2 since it directly leaks
   the target (it's built by thresholding `Usage_kWh` itself).
5. **Encoding for modeling:** one-hot encoding for `Load_Type` and `Day_of_week` (both nominal,
   no natural order — see notebook Section 3 in `week2_baseline_models.ipynb` for full reasoning).

## 5. EDA Findings

- **Data quality:** no missing values, no duplicate rows across all 35,040 records; the only
  issue found was the EU-format `date` column described above.
- **Outliers:** the IQR method flagged **328 outliers** (0.94% of rows) in `Usage_kWh`, all at
  the high end (peak production, not data errors) — kept in the dataset rather than removed.
- **Top 3 features correlated with `Usage_kWh`:** `CO2(tCO2)` (r≈0.988), `Lagging_Current_Reactive.Power_kVarh`
  (r≈0.896), `Lagging_Current_Power_Factor` (r≈0.386). (`High_Load` was excluded from this ranking
  since its correlation is artificial — it's derived directly from the target.)
- **Pattern discovered:** usage is low and flat overnight, then ramps up sharply from around 9 AM
  through the evening — a clear daytime industrial shift pattern rather than 24/7 operation.
- **Hypothesis:** energy spikes are most likely driven by the plant entering `Maximum_Load`
  production phases during weekday daytime hours.

<!-- Add screenshots of your actual notebook outputs to the data/ folder and they will render below -->

**Distribution of Usage_kWh:**
![Distribution of Usage_kWh](data/usage_kwh_distribution.png)

**Outlier boxplot:**
![Boxplot of outliers](data/boxplot_outliers.png)

**Correlation heatmap:**
![Correlation heatmap](data/correlation_heatmap.png)

**Average usage by load type:**
![Average usage by load type](data/avg_by_loadtype.png)

**Average usage by hour of day:**
![Average usage by hour](data/avg_by_hour.png)

## 6. Model Training Process

- Dropped `date`, `High_Load` (leakage), and `WeekStatus` (redundant with `is_weekend`).
- One-hot encoded `Load_Type` and `Day_of_week`.
- 80/20 train/test split, `random_state=42`.
- Trained: **Linear Regression**, **Ridge Regression** (both scaled with `StandardScaler`),
  **Decision Tree Regressor**, **Random Forest Regressor** (100 trees).
- Evaluated with MAE, RMSE, R² on the test set, plus 5-fold cross-validation mean RMSE.

## 7. Results

| Model             | MAE        | RMSE       | R²         | 5-fold CV RMSE |
| ----------------- | ---------- | ---------- | ---------- | -------------- |
| Linear Regression | 2.6134     | 4.1405     | 0.9849     | 4.6082         |
| Ridge Regression  | 2.6111     | 4.1402     | 0.9849     | 4.6062         |
| Decision Tree     | 0.5599     | 1.6508     | 0.9976     | 2.5933         |
| **Random Forest** | **0.3559** | **1.0479** | **0.9990** | **2.2078**     |

**Test RMSE comparison:**
![RMSE comparison](data/rmse_comparison.png)

**Predicted vs Actual (Random Forest, best model):**
![Predicted vs actual](data/predicted_vs_actual.png)

## 8. Conclusions

**Random Forest Regressor** is the best-performing baseline — lowest test RMSE/MAE, highest R²,
and the lowest 5-fold CV RMSE, meaning the advantage holds up beyond a single train/test split.
The single Decision Tree overfits noticeably (its test RMSE of 1.65 is meaningfully worse than
its own low error would suggest, and its CV RMSE of 2.59 confirms weaker generalization than
Random Forest's 2.21); Random Forest overfits far less thanks to averaging across 100 trees.
Linear/Ridge Regression barely overfit at all but have the weakest raw accuracy, since the true
relationship between these features and energy usage isn't purely linear. **Random Forest is the
model carried forward** as the Week 2 baseline.

## Repository Structure

```
.
├── data/
│   ├── Steel_industry_data.csv                    # raw dataset
│   ├── Steel_industry_data_engineered.csv         # saved by week2_eda.ipynb, used by week2_baseline_models.ipynb
│   ├── usage_kwh_distribution.png                 # screenshot
│   ├── boxplot_outliers.png                       # screenshot
│   ├── correlation_heatmap.png                    # screenshot
│   ├── avg_by_loadtype.png                        # screenshot
│   ├── avg_by_hour.png                            # screenshot
│   ├── rmse_comparison.png                        # screenshot
│   └── predicted_vs_actual.png                    # screenshot
├── week2_eda.ipynb
├── week2_baseline_models.ipynb
├── README.md
└── requirements.txt
```
