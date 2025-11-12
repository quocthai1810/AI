import json
import numpy as np
import matplotlib.pyplot as plt
import warnings

from data_loading import DataProcessor
from demand_forecasting_model import DemandForecaster
from dqn import DQNAgent
from env import InventoryEnvironment

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from math import sqrt

try:
    # statsmodels ARIMA
    from statsmodels.tsa.arima.model import ARIMA
except Exception:
    ARIMA = None

try:
    # prophet (new package name)
    from prophet import Prophet
except Exception:
    Prophet = None

warnings.filterwarnings('ignore')

# ===== 5. TRAINING PIPELINE =====
class RLInventoryOptimizer:
    """
    Main class để training và testing RL model
    """
    def __init__(self):
        self.data_processor = DataProcessor()
        # demand_forecaster will be instantiated later with selected features
        self.demand_forecaster = None
        self.dqn_agent = None
        self.env = None
        self.selected_features = None

    def prepare_data(self):
        """Chuẩn bị dữ liệu"""
        print("Đang tạo và xử lý dữ liệu...")

        # Load/create data
        raw_data = self.data_processor.load_sample_data()

        # Create features
        processed_data = self.data_processor.create_features(raw_data)

        return processed_data

    def load_selected_features(self, path=None):
        """Load selected feature list from selected_features.json (if exists)."""
        base_dir = '.'
        if path is None:
            path = 'selected_features.json'

        try:
            with open(path, 'r', encoding='utf-8') as f:
                j = json.load(f)
                sel = j.get('selected_features', [])
                self.selected_features = sel
                print(f"Loaded {len(sel)} selected features from {path}")
        except Exception as e:
            print(f"Could not load selected features from {path}: {e}")
            self.selected_features = None

    def train_demand_forecaster(self, data):
        """Training demand forecasting model"""
        print("Training demand forecasting model...")

        product_data = data[(data['product_id'] == "P0003") & (data['store_id'] == "S001")].copy()

        # load selected features if available
        if self.selected_features:
            self.demand_forecaster = DemandForecaster(feature_cols=self.selected_features)
        else:
            self.demand_forecaster = DemandForecaster()

        self.demand_forecaster.train(product_data)

        return product_data

    def evaluate_forecasters(self, df):
        """Train and evaluate 4 models: RandomForest, LinearRegression, ARIMA, Prophet.

        Returns a dict with metrics for each model and selects best by MAPE.
        """
        # Use chronological split: last 20% for test
        df = df.sort_values('date').reset_index(drop=True)

        # Prepare X/y for ML models using selected features if available
        if self.selected_features:
            features = [c for c in self.selected_features if c in df.columns]
        else:
            # fallback to some defaults similar to DemandForecaster defaults
            features = [c for c in ['is_weekend', 'month', 'day_of_week', 'day_of_month',
                                     'sales_lag_1', 'sales_lag_7', 'sales_mean_7', 'sales_std_7',
                                     'Discount','Price', 'Competitor Pricing','Epidemic','promotion'] if c in df.columns]

        y = df['Demand'].values
        n = len(df)
        split = int(n * 0.8)

        X = df[features].fillna(0).values if len(features) > 0 else None
        X_train = X[:split] if X is not None else None
        X_test = X[split:] if X is not None else None

        y_train = y[:split]
        y_test = y[split:]

        results = {}

        # Helper to compute metrics
        def compute_metrics(y_true, y_pred):
            mae = mean_absolute_error(y_true, y_pred)
            rmse = sqrt(mean_squared_error(y_true, y_pred))
            # avoid divide by zero
            with np.errstate(divide='ignore', invalid='ignore'):
                mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100
            # if y_true has zeros, mape may be nan; replace nan with large number
            if np.isnan(mape):
                mape = np.mean(np.abs(y_true - y_pred))  # fallback to MAE-like scale
            return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

        # 1) RandomForest (sklearn) trained on selected features
        if X_train is not None:
            rf = RandomForestRegressor(n_estimators=200, random_state=42)
            rf.fit(X_train, y_train)
            y_pred_rf = rf.predict(X_test)
            results['RandomForest'] = compute_metrics(y_test, y_pred_rf)
        else:
            results['RandomForest'] = None

        # 2) Linear Regression
        if X_train is not None:
            lr = LinearRegression()
            lr.fit(X_train, y_train)
            y_pred_lr = lr.predict(X_test)
            results['LinearRegression'] = compute_metrics(y_test, y_pred_lr)
        else:
            results['LinearRegression'] = None

        # 3) ARIMA (univariate) - trained on training demand history, forecast horizon len(y_test)
        if ARIMA is not None:
            try:
                arima_order = (5, 1, 0)
                model_arima = ARIMA(y_train, order=arima_order)
                model_arima_fit = model_arima.fit()
                y_pred_arima = model_arima_fit.forecast(steps=len(y_test))
                results['ARIMA'] = compute_metrics(y_test, y_pred_arima)
            except Exception as e:
                print(f"ARIMA failed: {e}")
                results['ARIMA'] = None
        else:
            results['ARIMA'] = None

        # 4) Prophet (univariate)
        if Prophet is not None:
            try:
                # Prophet expects a DataFrame with ds and y
                df_prophet = df[['date', 'Demand']].rename(columns={'date': 'ds', 'Demand': 'y'})
                train_prop = df_prophet.iloc[:split]
                test_prop = df_prophet.iloc[split:]

                m = Prophet()
                m.fit(train_prop)
                future = m.make_future_dataframe(periods=len(test_prop), freq='D')
                forecast = m.predict(future)
                y_pred_prophet = forecast['yhat'].values[-len(test_prop):]
                results['Prophet'] = compute_metrics(test_prop['y'].values, y_pred_prophet)
            except Exception as e:
                print(f"Prophet failed: {e}")
                results['Prophet'] = None
        else:
            results['Prophet'] = None

        # choose best model by lowest MAPE where available
        best_model = None
        best_mape = float('inf')
        for name, metrics in results.items():
            if metrics and 'MAPE' in metrics and metrics['MAPE'] < best_mape:
                best_mape = metrics['MAPE']
                best_model = name

        print('\nModel comparison results:')
        for name, metrics in results.items():
            print(f"{name}: {metrics}")

        print(f"\nBest model by MAPE: {best_model} (MAPE={best_mape:.3f})")

        return {'results': results, 'best_model': best_model}


    def plot_and_save_comparison(self, comparison_dict, out_path='model_comparison.png'):
        """Plot bar charts for MAE, RMSE, MAPE and save to file."""
        import matplotlib.pyplot as plt

        results = comparison_dict.get('results', {})
        # collect available metrics
        models = []
        maes = []
        rmses = []
        mapes = []
        for m, metrics in results.items():
            if metrics is None:
                continue
            models.append(m)
            maes.append(metrics.get('MAE', None))
            rmses.append(metrics.get('RMSE', None))
            mapes.append(metrics.get('MAPE', None))

        if len(models) == 0:
            print('No metrics to plot.')
            return None

        x = range(len(models))
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        axes[0].bar(x, maes, color='tab:blue')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models, rotation=45)
        axes[0].set_title('MAE by model')

        axes[1].bar(x, rmses, color='tab:orange')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(models, rotation=45)
        axes[1].set_title('RMSE by model')

        axes[2].bar(x, mapes, color='tab:green')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(models, rotation=45)
        axes[2].set_title('MAPE by model')

        plt.tight_layout()
        fig.savefig(out_path)
        print(f"Saved model comparison plot to {out_path}")
        plt.close(fig)

    def evaluate_on_full_dataset(self, df):
        """Train RandomForest and LinearRegression on the entire dataframe using selected features.

        Uses chronological split (last 20% as test). Returns metrics dict.
        """
        print('\nEvaluating on full dataset (all products/stores)...')
        df = df.sort_values('date').reset_index(drop=True)

        if self.selected_features:
            features = [c for c in self.selected_features if c in df.columns]
        else:
            features = [c for c in ['is_weekend', 'month', 'day_of_week', 'day_of_month',
                                     'sales_lag_1', 'sales_lag_7', 'sales_mean_7', 'sales_std_7',
                                     'Discount','Price', 'Competitor Pricing','Epidemic','promotion'] if c in df.columns]

        if len(features) == 0:
            raise RuntimeError('No features available to train on the full dataset.')

        # prepare X,y
        X = df[features].fillna(0).values
        y = df['Demand'].values
        n = len(df)
        split = int(n * 0.8)

        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        def metrics(y_true, y_pred):
            mae = mean_absolute_error(y_true, y_pred)
            rmse = sqrt(mean_squared_error(y_true, y_pred))
            with np.errstate(divide='ignore', invalid='ignore'):
                mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100
            if np.isnan(mape):
                mape = np.mean(np.abs(y_true - y_pred))
            return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

        # RandomForest
        rf = RandomForestRegressor(n_estimators=200, random_state=42)
        rf.fit(X_train, y_train)
        y_rf = rf.predict(X_test)
        rf_metrics = metrics(y_test, y_rf)

        # LinearRegression
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        y_lr = lr.predict(X_test)
        lr_metrics = metrics(y_test, y_lr)

        print('Full dataset results:')
        print(f"RandomForest: {rf_metrics}")
        print(f"LinearRegression: {lr_metrics}")

        return {'RandomForest': rf_metrics, 'LinearRegression': lr_metrics}


if __name__ == '__main__':
    # Quick run: prepare data, load selected features, train and compare models for a sample product
    import os

    # ensure current working directory is the project folder so relative paths work
    os.chdir(os.path.dirname(__file__) or '.')

    pipeline = RLInventoryOptimizer()
    data = pipeline.prepare_data()
    pipeline.load_selected_features(path='selected_features.json')
    # Evaluate on the full processed dataset first
    full_results = pipeline.evaluate_on_full_dataset(data)

    # Save full-dataset metrics to CSV
    try:
        import pandas as pd
        df_metrics = pd.DataFrame(full_results).T
        df_metrics.to_csv('full_dataset_comparison_metrics.csv')
        print('Saved full-dataset metrics to full_dataset_comparison_metrics.csv')
    except Exception as e:
        print(f'Could not save full-dataset metrics CSV: {e}')

    # Then evaluate for the example product (P0003 at S001)
    product_data = data[(data['product_id'] == "P0003") & (data['store_id'] == "S001")].copy()

    # Ensure product_data has 'Demand' and 'date'
    if 'Demand' not in product_data.columns:
        raise RuntimeError("Dataset does not contain 'Demand' column required for evaluation.")

    print('\nRunning model comparison on product P0003 at store S001...')
    comparison = pipeline.evaluate_forecasters(product_data)

    print('\nComparison summary:')
    print(comparison)
    # save comparison plot
    pipeline.plot_and_save_comparison(comparison, out_path='model_comparison.png')

    def setup_rl_environment(self, product_data):
        """Setup RL environment"""
        print("Thiết lập RL environment...")

        self.env = InventoryEnvironment(self.demand_forecaster, product_data)

        # Initialize DQN agent
        state_size = self.env.observation_space.shape[0]
        action_size = self.env.action_space.n
        self.dqn_agent = DQNAgent(state_size, action_size)

    def train_rl_agent(self, episodes=1000):
        """Training RL agent"""
        print(f"Training RL agent trong {episodes} episodes...")

        scores = []

        for episode in range(episodes):
            state = self.env.reset()
            total_reward = 0

            while True:
                action = self.dqn_agent.act(state)
                next_state, reward, done, info = self.env.step(action)

                self.dqn_agent.remember(state, action, reward, next_state, done)

                state = next_state
                total_reward += reward

                if done:
                    break

            scores.append(total_reward)

            # Experience replay
            if len(self.dqn_agent.memory) > 32:
                self.dqn_agent.replay()

            # Update target network
            if episode % 1 == 0:
                self.dqn_agent.update_target_network()
                avg_score = np.mean(scores[-100:])
                print(f"Episode {episode}, Avg Score: {avg_score:.2f}, Epsilon: {self.dqn_agent.epsilon:.3f}")

        return scores

    def evaluate_model(self):
        """Đánh giá hiệu suất model"""
        print("Đang đánh giá model...")

        state = self.env.reset()
        total_reward = 0
        actions = []
        rewards = []
        inventories = []

        while True:
            # Sử dụng policy đã học (không exploration)
            q_values = self.dqn_agent.q_network.predict(state.reshape(1, -1), verbose=0)
            action = np.argmax(q_values[0])

            next_state, reward, done, info = self.env.step(action)

            actions.append(action)
            rewards.append(reward)
            inventories.append(self.env.current_inventory)

            total_reward += reward
            state = next_state

            if done:
                break

        print(f"Total Reward: {total_reward:.2f}")
        print(f"Average Action (Order Quantity): {np.mean(actions):.2f}")
        print(f"Average Daily Reward: {np.mean(rewards):.2f}")

        return {
            'total_reward': total_reward,
            'actions': actions,
            'rewards': rewards,
            'inventories': inventories
        }

    def visualize_results(self, training_scores, evaluation_results):
        """Visualization kết quả"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Training progress
        axes[0, 0].plot(training_scores)
        axes[0, 0].set_title('Training Progress (Episode Rewards)')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')

        # Actions distribution
        axes[0, 1].hist(evaluation_results['actions'], bins=20, alpha=0.7)
        axes[0, 1].set_title('Action Distribution (Order Quantities)')
        axes[0, 1].set_xlabel('Order Quantity')
        axes[0, 1].set_ylabel('Frequency')

        # Daily rewards
        axes[1, 0].plot(evaluation_results['rewards'])
        axes[1, 0].set_title('Daily Rewards')
        axes[1, 0].set_xlabel('Day')
        axes[1, 0].set_ylabel('Reward')

        # Inventory levels
        axes[1, 1].plot(evaluation_results['inventories'])
        axes[1, 1].set_title('Inventory Levels')
        axes[1, 1].set_xlabel('Day')
        axes[1, 1].set_ylabel('Inventory')

        plt.tight_layout()
        plt.show()