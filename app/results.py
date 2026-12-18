"""Results copied from the notebook outputs (5-fold CV on the training part, Section 10-12)."""
import pandas as pd

CV = pd.DataFrame([
    ('Gradient Boosting (tuned)', 1.53491, 9.22503, 3.01597, 0.99996, 0.94740),
    ('Random Forest (tuned)',     1.25718, 19.94504, 4.31188, 0.99992, 1.70621),
    ('Random Forest',             1.27270, 19.70995, 4.32636, 0.99992, 1.73827),
    ('Decision Tree',            1.55400, 33.73995, 5.68636, 0.99986, 0.00000),
    ('Gradient Boosting',        4.82301, 45.70335, 6.75474, 0.99981, 5.69032),
    ('KNN',                      4.06881, 59.59876, 7.69348, 0.99975, 6.03028),
    ('Linear Regression',       14.49691, 466.93360, 21.58523, 0.99806, 21.57587),
    ('Ridge',                   14.53297, 466.96584, 21.58633, 0.99806, 21.57659),
    ('Baseline (mean)',        403.35770, 241922.64682, 491.71893, -0.00023, 491.82539),
], columns=['Model', 'CV MAE', 'CV MSE', 'CV RMSE', 'CV R²', 'Train RMSE'])

TUNING = pd.DataFrame([
    ('Random Forest', 4.32636, 4.31188, 0.99992, 0.99992, 0.33),
    ('Gradient Boosting', 6.75474, 3.01597, 0.99981, 0.99996, 55.35),
], columns=['Model', 'RMSE before', 'RMSE after', 'R² before', 'R² after', 'RMSE improvement %'])

GRID = pd.DataFrame([
    ('Random Forest', 'n_estimators', '100, 300', '300'),
    ('Random Forest', 'max_depth', '10, 20, None', '20'),
    ('Random Forest', 'min_samples_leaf', '1, 3', '1'),
    ('Gradient Boosting', 'n_estimators', '100, 300, 500', '500'),
    ('Gradient Boosting', 'learning_rate', '0.05, 0.1, 0.2', '0.1'),
    ('Gradient Boosting', 'max_depth', '3, 5', '5'),
], columns=['Model', 'Parameter', 'Values tried', 'Best'])

MODEL_NOTES = {
    'Baseline (mean)': 'Always predicts the average sales: the reference every model must beat.',
    'Linear Regression': 'Straight-line (weighted sum) fit: cannot multiply price by discount, so it underfits.',
    'Ridge': 'Linear Regression with a small penalty: same underfitting.',
    'KNN': 'Averages the 5 most similar orders.',
    'Decision Tree': 'If-else rules: fits the training data perfectly (RMSE 0) but overfits.',
    'Random Forest': 'Averages many trees: lower variance than one tree.',
    'Gradient Boosting': 'Trees built one after another, each fixing the previous errors: best after tuning.',
}
