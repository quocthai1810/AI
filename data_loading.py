import pandas as pd
# ===== 1. DATA LOADING & PREPROCESSING =====
class DataProcessor:
    def __init__(self):
        self.label_encoders = {}

    def load_sample_data(self):
        # Đường dẫn dataset
        df = pd.read_csv("sales_data.csv")

        #  RENAME COLUMNS (chuẩn hóa tên)
        df.rename(columns={
            'Date': 'date',
            'Store ID': 'store_id',
            'Product ID': 'product_id',
            'Promotion': 'promotion'
        }, inplace=True)

        # Đảm bảo kiểu dữ liệu date-time
        df['date'] = pd.to_datetime(df['date'])

        # TẠO TIME FEATURES
        df['month'] = df['date'].dt.month
        df['day_of_week'] = df['date'].dt.weekday
        df['day_of_month'] = df['date'].dt.day
        df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)




        return df


    def create_features(self, df):
        """
        Tạo các features cho mô hình
        """
        # Sort để tạo lag và rolling
        df = df.sort_values(['store_id', 'product_id', 'date'])

        # Lag features (lùi 1 ngày, 7 ngày, 30 ngày)
        for lag in [1, 7, 30]:
            df[f'sales_lag_{lag}'] = df.groupby(['store_id', 'product_id'])['Units Sold'].shift(lag)

        # Rolling statistics (trung bình và std)
        for window in [7, 30]:
            df[f'sales_mean_{window}'] = (
                df.groupby(['store_id', 'product_id'])['Units Sold']
                  .rolling(window)
                  .mean()
                  .values
            )
            df[f'sales_std_{window}'] = (
                df.groupby(['store_id', 'product_id'])['Units Sold']
                  .rolling(window)
                  .std()
                  .values
            )

        # Fill NaN values
        df = df.fillna(method='bfill').fillna(0)

        return df
