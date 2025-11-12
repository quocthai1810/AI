import numpy as np
import matplotlib.pyplot as plt
import warnings

from data_loading import DataProcessor
from demand_forecasting_model import DemandForecaster
from dqn import DQNAgent
from env import InventoryEnvironment
warnings.filterwarnings('ignore')

# ===== 5. TRAINING PIPELINE =====
class RLInventoryOptimizer:
    """
    Main class để training và testing RL model
    """
    def __init__(self):
        self.data_processor = DataProcessor()
        self.demand_forecaster = DemandForecaster()
        self.dqn_agent = None
        self.env = None

    def prepare_data(self):
        """Chuẩn bị dữ liệu"""
        print("Đang tạo và xử lý dữ liệu...")

        # Load/create data
        raw_data = self.data_processor.load_sample_data()

        # Create features
        processed_data = self.data_processor.create_features(raw_data)

        return processed_data

    def train_demand_forecaster(self, data):
        """Training demand forecasting model"""
        print("Training demand forecasting model...")

        product_data = data[(data['product_id'] == "P0003") & (data['store_id'] == "S001")].copy()


        self.demand_forecaster.train(product_data)

        return product_data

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