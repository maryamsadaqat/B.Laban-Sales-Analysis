"""Rebuilds the final B.Laban model exactly as in the notebook (Sections 6, 8, 10-12) and saves it.
Run:  python train_model.py   (the app also does this automatically if model.joblib is missing)"""
import json, sys
import numpy as np, pandas as pd, joblib, sklearn
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).parent
# data lives in app/data (standalone) or in the repository root (one level up)
DATA = HERE / 'data' if (HERE / 'data').exists() else HERE.parent
FEATURES = ['Quantity', 'Discount_Rate', 'Has_Discount', 'Gross_Amount']   # final features chosen by voting
BEST_PARAMS = {'learning_rate': 0.1, 'max_depth': 5, 'n_estimators': 500}  # GridSearchCV result

def make_features(df, art):
    """Raw order values -> the 4 scaled model inputs (same steps as the notebook)."""
    out = pd.DataFrame(index=df.index)
    gross = (df['Unit_Price'] * df['Quantity']).round(2)
    out['Quantity'] = art['minmax'].transform(df[['Quantity']].astype(float))[:, 0]
    sc = art['std'].transform(pd.DataFrame({'Gross_Amount': gross, 'Discount_Rate': df['Discount_Rate']}))
    out['Discount_Rate'] = sc[:, 1]
    out['Has_Discount'] = (df['Discount_Rate'] > 0)
    out['Gross_Amount'] = sc[:, 0]
    return out[FEATURES]

def train(data_path=DATA / 'blaban_train_cleaned.csv'):
    df = pd.read_csv(data_path)
    X = df.drop(columns='Total_Sales'); y = df['Total_Sales']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)   # same split as notebook
    X_tr, X_te = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
    y_tr, y_te = y_tr.reset_index(drop=True), y_te.reset_index(drop=True)
    g_tr = (X_tr['Unit_Price'] * X_tr['Quantity']).round(2)
    art = {  # scalers are fitted on the TRAINING part only
        'std': StandardScaler().fit(pd.DataFrame({'Gross_Amount': g_tr, 'Discount_Rate': X_tr['Discount_Rate']})),
        'minmax': MinMaxScaler().fit(X_tr[['Quantity']].astype(float))}
    model = GradientBoostingRegressor(random_state=42, **BEST_PARAMS).fit(make_features(X_tr, art), y_tr)
    pred = model.predict(make_features(X_te, art))
    metrics = {'MAE': mean_absolute_error(y_te, pred), 'MSE': mean_squared_error(y_te, pred),
               'RMSE': float(np.sqrt(mean_squared_error(y_te, pred))), 'R2': r2_score(y_te, pred),
               'n_train': len(X_tr), 'n_test': len(X_te),
               'train_max_gross': float(g_tr.max()), 'train_max_total': float(y_tr.max()),
               'price_range': [float(X_tr['Unit_Price'].min()), float(X_tr['Unit_Price'].max())],
               'qty_range': [int(X_tr['Quantity'].min()), int(X_tr['Quantity'].max())]}
    return {'model': model, 'art': art, 'metrics': metrics, 'features': FEATURES, 'sklearn_version': sklearn.__version__}

def holdout(bundle, data_path=DATA / 'blaban_train_cleaned.csv'):
    """The untouched 20% test part (same split as the notebook) with the model's predictions."""
    df = pd.read_csv(data_path)
    _, te = train_test_split(df, test_size=0.2, random_state=42)
    te = te.reset_index(drop=True)
    te['Predicted'] = bundle['model'].predict(make_features(te, bundle['art']))
    return te

if __name__ == '__main__':
    bundle = train()
    joblib.dump(bundle, HERE / 'model.joblib')
    json.dump(bundle['metrics'], open(HERE / 'metrics.json', 'w'), indent=2)
    print({k: round(v, 5) if isinstance(v, float) else v for k, v in bundle['metrics'].items()})
