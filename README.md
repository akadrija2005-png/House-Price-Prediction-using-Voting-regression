# 🏠 House Price Prediction using Voting Regressor

A regression project that estimates house sale prices in King County, USA, by averaging the predictions of Random Forest, Gradient Boosting and XGBoost.

## 📌 Overview
This is a **supervised regression** project. It covers the full process: exploring the data, creating features, comparing eight algorithms, combining the best three, explaining the predictions and pricing a new home.

## 🎯 Problem Statement
Valuing a house manually is difficult and prone to bias. This project builds an automated model that predicts `price` from a home's size, quality, age and location.

## 📊 Dataset
`kc_house_data.csv`: 21,613 sales from 2014-2015, with 21 columns and no missing values.

| Group | Columns |
|---|---|
| Target | `price` |
| Structure | `bedrooms`, `bathrooms`, `floors`, `sqft_living`, `sqft_lot`, `sqft_above`, `sqft_basement` |
| Quality | `waterfront`, `view`, `condition`, `grade` |
| Time | `date`, `yr_built`, `yr_renovated` |
| Location | `zipcode`, `lat`, `long` |
| Neighbourhood | `sqft_living15`, `sqft_lot15` |

### 🔑 Key data facts
- 💰 Median price is $450,000 and mean price about $540,000, so prices are right-skewed.
- 🏗️ Median price rises strongly with `grade`.
- 🌊 Waterfront homes have a much higher median price ($1.4 million against $450,000).
- 📍 Price differs widely between zipcodes.

## 📁 Project Files
- `House_Price_Voting_Regression.ipynb`: the full analysis and model
- `kc_house_data.csv`: the dataset
- `house_price_model.pkl`: saved model and preprocessing objects, created when the notebook runs

## 🛠️ Tech Stack
Python, pandas, numpy, matplotlib, seaborn, scikit-learn, XGBoost, SHAP, joblib, Jupyter Notebook / Google Colab

## 🚀 How to Run
1. Install the libraries:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap joblib notebook
   ```
2. Keep the notebook and `kc_house_data.csv` in the same folder.
3. Open the notebook and run all cells.

`RUN_TUNING = False` (default) uses preset model settings taken from the class notebook. Set it to `True` to run a new randomized search, which takes much longer.

## 🔄 Workflow
1. 🔍 **Exploratory data analysis:** distributions, box plots, location map and correlation heatmap, in a lavender, yellow, purple and violet theme.
2. 🧩 **Feature engineering:**
   - `sale_year`, `sale_month` from the sale date
   - `house_age`, `is_renovated`, `years_since_renovation`
   - `living_to_lot_ratio`, `bath_to_bed_ratio`, `living_space_pct`
3. ✂️ **Preprocessing:** 80/20 train-test split, zipcode target encoding from training data only, standard scaling and log-transform of price.
4. ⚖️ **Model comparison:** Linear, Ridge, Lasso, KNN, Decision Tree, Random Forest, Gradient Boosting and XGBoost on a validation split.
5. 🤝 **Voting Regressor:** equal-weight average of the top three.
6. 💡 **Explainability:** feature importance and SHAP (XGBoost member).
7. 🏷️ **Inference:** price prediction for a sample home.

## 🧠 Why a Voting Regressor?
- 🌲 **Random Forest** builds many trees independently and averages them, which reduces variance.
- 📈 **Gradient Boosting** builds trees one after another, each correcting earlier errors.
- ⚡ **XGBoost** is a regularised and faster form of boosting.

Averaging them can balance out individual mistakes, although it does not always beat the best single model.

## 📏 Evaluation Metrics
- **R²:** share of price variation explained (higher is better).
- **MAE:** average error in dollars (lower is better).
- **MSE / RMSE:** penalise large errors more (lower is better).

## 🏆 Results (test data)

| Model | R² | MAE |
|---|---|---|
| Voting Regressor | 0.906 | ~$63,900 |
| Gradient Boosting | 0.911 | ~$63,200 |
| XGBoost | 0.907 | ~$63,400 |
| Random Forest | 0.868 | ~$72,400 |

Main price drivers: zipcode, living area, grade and latitude.

## 🏡 Sample Prediction
A 3-bedroom, 2.5-bathroom, 2,000 sq ft, grade 7 home built in 1990 in zipcode 98001 is estimated at about **$271,000** (2015 market).

## ⚠️ Limitations
- Gradient Boosting alone scores slightly higher than the ensemble.
- Training R² (0.97) is higher than test R² (0.91), which shows some overfitting.
- Prices reflect the 2014-2015 market, not current values.

## 🔮 Future Improvements
- Choose ensemble weights using cross-validation.
- Retune the models on the current features.
- Add newer sales data.
