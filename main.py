# ===== 6. MAIN EXECUTION =====
from training_pipeline import RLInventoryOptimizer


def main():
    """
    Hàm main để chạy toàn bộ pipeline
    """
    # Khởi tạo optimizer
    optimizer = RLInventoryOptimizer()

    # Bước 1: Chuẩn bị dữ liệu
    data = optimizer.prepare_data()

    # Bước 2: Train demand forecasting model
    product_data = optimizer.train_demand_forecaster(data)


    # Bước 3: Setup RL environment
    optimizer.setup_rl_environment(product_data)

    # Bước 4: Train RL agent
    training_scores = optimizer.train_rl_agent(episodes=10)

    # Bước 5: Evaluate model
    evaluation_results = optimizer.evaluate_model()

    # Bước 6: Visualize results
    optimizer.visualize_results(training_scores, evaluation_results)

    print("\n=== KẾT QUẢ CUỐI CÙNG ===")
    print(f"Model đã được training và đánh giá thành công!")
    print(f"Total reward trong evaluation: {evaluation_results['total_reward']:.2f}")

# Chạy chương trình
if __name__ == "__main__":
    main()