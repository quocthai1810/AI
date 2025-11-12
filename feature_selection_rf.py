"""feature_selection_rf.py

Compute Random Forest feature importances for predicting `Demand`.

Outputs:
 - feature_importances.csv : full list of features with importance
 - selected_features.txt    : selected important features (cumulative >= 0.95, min 5, max 30)

Run this script from the project folder, for example:
    python "d:\\AI\\DRL Project\\feature_selection_rf.py"
"""
import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


def load_and_preprocess(csv_path):
    df = pd.read_csv(csv_path)

    # Drop identifiers if present
    for c in ['Store ID', 'Product ID']:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Parse date if exists, then drop it before modelling
    if 'Date' in df.columns:
        try:
            df['Date'] = pd.to_datetime(df['Date'])
        except Exception:
            # ignore parsing errors
            pass

    # Ensure categorical columns are treated as category if exist
    categorical_cols = ['Category', 'Region', 'Weather Condition', 'Seasonality']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype('category')

    # Simple one-hot encoding consistent with preprocessing
    df_encoded = pd.get_dummies(df, drop_first=True)

    if 'Demand' not in df_encoded.columns:
        raise RuntimeError("Target column 'Demand' not found in the dataset after encoding.")

    X = df_encoded.drop(columns=['Demand'])
    # Drop Date if still present
    if 'Date' in X.columns:
        X = X.drop(columns=['Date'])

    y = df_encoded['Demand']
    return X, y


def train_and_get_importances(X, y, random_state=42):
    # Split to avoid overfitting when estimating importances
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    rf = RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1)
    rf.fit(X_train, y_train)
    importances = rf.feature_importances_
    return rf, importances


def select_features_by_cumulative_importance(feature_series, cum_threshold=0.95, min_features=5, max_features=30):
    # feature_series: pd.Series indexed by feature name, sorted descending
    cum = feature_series.cumsum()
    # choose features until cumulative >= threshold
    selected = feature_series[cum <= cum_threshold].index.tolist()
    # ensure we include the first feature exceeding threshold (if none selected yet)
    if len(selected) == 0 and len(feature_series) > 0:
        selected = [feature_series.index[0]]

    # if threshold too strict, ensure at least min_features
    if len(selected) < min_features:
        selected = feature_series.index[:min_features].tolist()

    # cap at max_features
    selected = selected[:max_features]
    return selected


def main():
    base_dir = os.path.dirname(__file__)
    csv_path = os.path.join(base_dir, 'sales_data.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot find data file: {csv_path}")

    print(f"Loading data from {csv_path}...")
    X, y = load_and_preprocess(csv_path)
    print(f"Data loaded. Features: {X.shape[1]}, Samples: {X.shape[0]}")

    print("Training Random Forest to compute feature importances (this may take a moment)...")
    rf, importances = train_and_get_importances(X, y)

    feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)

    # Save full importances
    out_csv = os.path.join(base_dir, 'feature_importances.csv')
    feat_imp.to_csv(out_csv, header=['importance'])
    print(f"Wrote full feature importances to {out_csv}")

    # Select features
    selected = select_features_by_cumulative_importance(feat_imp, cum_threshold=0.95, min_features=5, max_features=30)

    out_txt = os.path.join(base_dir, 'selected_features.txt')
    with open(out_txt, 'w', encoding='utf-8') as f:
        for feat in selected:
            f.write(f"{feat}\n")

    out_json = os.path.join(base_dir, 'selected_features.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({'selected_features': selected}, f, ensure_ascii=False, indent=2)

    print('\nTop 20 features by importance:')
    print(feat_imp.head(20).to_string())

    print(f"\nSelected {len(selected)} features (saved to {out_txt} and {out_json})")


if __name__ == '__main__':
    main()
