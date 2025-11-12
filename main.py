# ===== 6. MAIN EXECUTION =====
import os
import argparse
from typing import Optional

from training_pipeline import RLInventoryOptimizer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def main(run_product: Optional[str] = None, run_rl: bool = False, episodes: int = 10):
    """Entry point for running the pipeline.

    The script is intentionally conservative by default. Use flags to run heavy
    operations. This keeps `main.py` synchronized with the updated pipeline API.

    Args:
        run_full: if True, run evaluate_on_full_dataset (RF vs Linear on entire dataset)
        run_product: if provided as "<PRODUCT_ID>:<STORE_ID>", run per-product model comparison
        run_rl: if True, set up environment and train RL agent (potentially long)
        episodes: number of RL training episodes when run_rl is True
    """

    # ensure working dir is project folder so relative paths resolve
    os.chdir(os.path.dirname(__file__) or '.')

    optimizer = RLInventoryOptimizer()
    optimizer.load_selected_features(path='selected_features.json')

    print('Preparing data...')
    data = optimizer.prepare_data()

    # Determine whether to run per-product or full-dataset comparison
    if run_product:
        try:
            prod, store = run_product.split(':')
        except Exception:
            raise ValueError('run_product must be in format PRODUCT_ID:STORE_ID (e.g. P0003:S001)')

        product_data = data[(data['product_id'] == prod) & (data['store_id'] == store)].copy()
        if product_data.empty:
            print(f'No data found for product {prod} at store {store}')
            return

        print(f'Running 4-model comparison for product {prod} at store {store}...')
        comparison = optimizer.evaluate_forecasters(product_data)
        out_img = f'model_comparison_{prod}_{store}.png'
        optimizer.plot_and_save_comparison(comparison, out_path=out_img)
        print(f'Saved comparison image to {out_img}')
        best_model = comparison.get('best_model')
        used_product_data = product_data
    else:
        # no product specified -> run 4-model comparison on full dataset
        print('Running 4-model comparison on full dataset...')
        comparison = optimizer.evaluate_forecasters(data)
        out_img = 'model_comparison_full.png'
        optimizer.plot_and_save_comparison(comparison, out_path=out_img)
        print(f'Saved comparison image to {out_img}')
        best_model = comparison.get('best_model')
        used_product_data = data

    print(f'Best model from comparison: {best_model}')

    # If RL requested, train RL using the best model (only RF or LinearRegression are supported for feature-based env)
    if run_rl:
        # choose RL-capable model
        rl_model_name = None
        if best_model in ('RandomForest', 'LinearRegression'):
            rl_model_name = best_model
        else:
            # fallback to RandomForest for RL if best is univariate (ARIMA/Prophet)
            rl_model_name = 'RandomForest'

        print(f'Preparing demand predictor for RL using model: {rl_model_name}')

        # create DemandForecaster and override internal estimator to desired model
        # instantiate with selected features
        from demand_forecasting_model import DemandForecaster as DFClass

        df_forecaster = DFClass(feature_cols=optimizer.selected_features)
        if rl_model_name == 'RandomForest':
            df_forecaster.model = RandomForestRegressor(n_estimators=200, random_state=42)
        else:
            df_forecaster.model = LinearRegression()

        # Train on the used_product_data (if full dataset, this trains on full set)
        print('Training demand predictor for RL...')
        df_forecaster.train(used_product_data)

        # inject predictor into optimizer and run RL
        optimizer.demand_forecaster = df_forecaster
        print('Setting up RL environment...')
        # RL environment expects product-level data; if we ran full dataset but want RL, try to use a default product
        if run_product:
            rl_product_data = used_product_data
        else:
            # choose a default product/store pair (first unique) for RL
            first_row = data.iloc[0]
            p = first_row['product_id']
            s = first_row['store_id']
            rl_product_data = data[(data['product_id'] == p) & (data['store_id'] == s)].copy()
            print(f'No product specified for RL; defaulting to {p}:{s}')

        optimizer.setup_rl_environment(rl_product_data)
        print(f'Training RL agent for {episodes} episodes...')
        training_scores = optimizer.train_rl_agent(episodes=episodes)
        print('Evaluating RL agent...')
        eval_results = optimizer.evaluate_model()
        optimizer.visualize_results(training_scores, eval_results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run training pipeline tasks (safe defaults).')
    parser.add_argument('--full', action='store_true', help='Evaluate RF vs Linear on full dataset')
    parser.add_argument('--product', type=str, default=None,
                        help='Run per-product comparison. Format PRODUCT_ID:STORE_ID (e.g. P0003:S001)')
    parser.add_argument('--rl', action='store_true', help='Train RL agent (may be long)')
    parser.add_argument('--episodes', type=int, default=10, help='Number of episodes for RL training')

    args = parser.parse_args()
    # Note: main decides full vs product by presence of --product; --full is kept for compatibility
    main(run_product=args.product, run_rl=args.rl, episodes=args.episodes)