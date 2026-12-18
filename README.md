# B.Laban Sales Analysis

Predicting customer spending (`Total_Sales`) at B.Laban and finding what drives it.
A regression project: data cleaning, feature engineering, seven models, tuning, and a Streamlit app.

## Results

| | |
|---|---|
| Final model | Gradient Boosting (tuned: `learning_rate=0.1`, `max_depth=5`, `n_estimators=500`) |
| Features | `Quantity`, `Discount_Rate`, `Has_Discount`, `Gross_Amount` (chosen by filter + RFE + Lasso voting) |
| Test MAE / RMSE / R² | **1.49 / 3.04 / 0.99996** (1,400 untouched orders) |
| 5-fold CV RMSE | 3.02 (tuned Gradient Boosting) |

**Key finding.** `Total_Sales ≈ Unit_Price × Quantity × (1.14 − Discount_Rate)`: a 14% tax minus the discount.
Order value and discount decide the amount; branch, product, membership, weather and time add nothing measurable.

### Model comparison (5-fold CV on the training part)

| Model | CV RMSE |
|---|---|
| Gradient Boosting (tuned) | **3.016** |
| Random Forest (tuned) | 4.312 |
| Random Forest | 4.326 |
| Decision Tree | 5.686 |
| Gradient Boosting | 6.755 |
| KNN (k=5) | 7.693 |
| Linear Regression | 21.585 |
| Ridge | 21.586 |
| Baseline (mean) | 491.719 |

Linear models underfit because the bill is a *product* of features, which a linear model cannot represent.

## Repository

```
B.Laban/
├── CT-24015_CT-24012_CT-24005.ipynb   notebook: Phase 1 (preprocessing) + Phase 2 (modelling)
├── blaban_train.csv / blaban_test.csv                raw data
├── blaban_train_cleaned.csv / blaban_test_cleaned.csv  cleaned data
├── blaban_unseen_predictions.csv      predictions for blaban_test.csv
├── app/                               Streamlit app
├── docs/                              project report and presentation
└── requirements.txt
```

## Pipeline

1. **Clean**: placeholder prices (9999.99) and non-positive quantities are repaired using the 14% tax rule; impossible ages become missing.
2. **Split**: 80% train / 20% test (`random_state=42`); the test part is used once, at the end.
3. **Preprocess** (fitted on train only): median / "Unknown" imputation, engineered features (`Month`, `Day_of_Week`, `Is_Delivery`, `Has_Discount`, `Gross_Amount`), one-hot encoding, scaling.
4. **Select features**: voting across filter, RFE and Lasso keeps 4 of 61 columns.
5. **Compare models** with 5-fold cross-validation, then **tune** Random Forest and Gradient Boosting with `GridSearchCV`.
6. **Evaluate** once on the untouched test split and **predict** the 3,000 unseen transactions.

## Run

```bash
pip install -r requirements.txt
```

**Notebook:** open `CT-24015_CT-24012_CT-24005.ipynb` in Jupyter or VS Code and run all cells (keep the CSV files next to it).

**App:**
```bash
cd app
streamlit run app.py
```
Pages: Home, Predict (price, quantity, discount → total), Explore (filterable charts), Models (comparison, tuning, test results), Batch (upload a CSV, download predictions).
The app rebuilds the final model from `blaban_train_cleaned.csv` if `app/model.joblib` does not match your scikit-learn version. To rebuild it manually: `python app/train_model.py`.

## Limitations

- The model mostly recomputes the bill, so a near-perfect score does not mean customer behaviour is predictable.
- Tree models cannot predict outside the range they saw (unit price 40–180, quantity 1–11).
- The data covers January to mid-April 2024 and the discount has only four values (0, 5, 10, 15%).
- The tuning grid was small; the best `n_estimators` sat at the edge of it.

## Authors

Maryam Sadaqat, Ayesha Imran, Palwisha Hussain
