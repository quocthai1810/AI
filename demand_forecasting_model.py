import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
# ===== 3. DEMAND FORECASTING MODEL =====
class DemandForecaster:
    """
    Mô hình dự báo nhu cầu sử dụng Random Forest
    Có thể thay thế bằng các mô hình khác như LSTM, Prophet, etc.

    Can accept an explicit list of feature columns (selected features). If none
    provided, it falls back to a sensible default list.
    """
    def __init__(self, feature_cols=None):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False
        # allow injection of selected features
        self.user_feature_cols = feature_cols
        self.feature_cols = []

    def prepare_features(self, df):
        # If user provided a feature list, prefer that (only keep columns that exist)
        if self.user_feature_cols is not None:
            feature_cols = [c for c in self.user_feature_cols if c in df.columns]
        else:
            feature_cols = [
                'is_weekend', 'month',
                'day_of_week', 'day_of_month',
                'sales_lag_1', 'sales_lag_7',
                'sales_mean_7', 'sales_std_7',
                'Discount','Price', 'Competitor Pricing','Epidemic','promotion'
            ]

        # Giữ lại cột tồn tại
        available_cols = [c for c in feature_cols if c in df.columns]
        if len(available_cols) == 0:
            raise ValueError("Không có cột feature nào tồn tại trong DataFrame!")
        self.feature_cols = available_cols  # lưu lại

        X = df[available_cols].fillna(0)
        y = df['Demand'] if 'Demand' in df.columns else None

        if len(X) == 0:
            raise ValueError("DataFrame không có dòng nào để train!")

        return X, y


    def train(self, df):
        """Training mô hình dự báo"""
        X, y = self.prepare_features(df)

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train model
        self.model.fit(X_scaled, y)
        self.is_fitted = True

        # Evaluate
        y_pred = self.model.predict(X_scaled)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))

        print(f"Demand Forecasting Model Performance:")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")

        return self

    def predict(self, features):
        """Dự báo nhu cầu"""
        if not self.is_fitted:
            raise ValueError("Model chưa được training!")

        features = np.array(features).reshape(1, -1) if len(np.array(features).shape) == 1 else np.array(features)
        features_scaled = self.scaler.transform(features)
        return self.model.predict(features_scaled)
