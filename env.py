import gymnasium as gym
from gymnasium import spaces
import numpy as np
# ===== 2. REINFORCEMENT LEARNING ENVIRONMENT =====
class InventoryEnvironment(gym.Env):
    """
    Custom environment cho bài toán tối ưu tồn kho
    """
    def __init__(self, demand_predictor, product_data, holding_cost=1, stockout_cost=10,
                 ordering_cost=5, max_inventory=400):
        super().__init__()

        self.demand_predictor = demand_predictor
        self.product_data = product_data.reset_index(drop=True)
        self.holding_cost = holding_cost
        self.stockout_cost = stockout_cost
        self.ordering_cost = ordering_cost
        self.max_inventory = max_inventory

        # Action space: số lượng đặt hàng (0 to max_inventory)
        self.action_space = spaces.Discrete(max_inventory + 1)

        # State space: [current_inventory, predicted_demand, features...]
        self.observation_space = spaces.Box(
            low=0, high=max_inventory,
            shape=(9,), dtype=np.float32  # Bớt 1 feature vì bỏ temperature
        )

        self.reset()

    def reset(self):
        """Reset environment"""
        self.current_step = 0
        self.current_inventory = np.random.randint(0, 100)
        self.total_reward = 0

        return self._get_state()

    def _get_state(self):
        """Lấy state hiện tại"""
        if self.current_step >= len(self.product_data):
            return np.zeros(9)

        row = self.product_data.iloc[self.current_step]

        # Dự báo nhu cầu
        features = self._prepare_features(row)
        predicted_demand = self.demand_predictor.predict([features])[0]

        state = np.array([
            self.current_inventory,
            predicted_demand,
            row['promotion'],
            row['is_weekend'],
            row['month'],
            row['day_of_week'],
            row.get('sales_lag_1', 0),
            row.get('sales_mean_7', 0),
            row.get('sales_std_7', 0)
        ], dtype=np.float32)

        return state

    def _prepare_features(self, row):
        """Chuẩn bị features cho demand predictor"""
        return [row.get(c, 0) for c in self.demand_predictor.feature_cols]

    def step(self, action):
        """Thực hiện action và return new state, reward, done, info"""
        if self.current_step >= len(self.product_data) - 1:
            return self._get_state(), 0, True, {}

        # Action là số lượng đặt hàng
        order_quantity = action

        # Cập nhật tồn kho
        self.current_inventory += order_quantity

        # Lấy actual demand
        actual_demand = self.product_data.iloc[self.current_step]['Demand']

        # Tính toán reward
        reward = self._calculate_reward(order_quantity, actual_demand)

        # Cập nhật inventory sau khi bán
        sold_quantity = min(self.current_inventory, actual_demand)
        self.current_inventory = max(0, self.current_inventory - actual_demand)

        self.current_step += 1
        self.total_reward += reward

        done = self.current_step >= len(self.product_data) - 1

        info = {
            'sold_quantity': sold_quantity,
            'actual_demand': actual_demand,
            'stockout': max(0, actual_demand - self.current_inventory - order_quantity)
        }

        return self._get_state(), reward, done, info

    def _calculate_reward(self, order_quantity, actual_demand):
        """Tính reward function"""
        # Chi phí đặt hàng
        ordering_cost = self.ordering_cost * (1 if order_quantity > 0 else 0)
        

        # Chi phí lưu trữ
        inventory_after_order = self.current_inventory + order_quantity
        holding_cost = self.holding_cost * max(0, inventory_after_order - actual_demand)
        

        # Chi phí thiếu hàng
        stockout_cost = self.stockout_cost * max(0, actual_demand - inventory_after_order)
        
        # Revenue (giả sử giá = 10 per unit)
        revenue = 10 * min(inventory_after_order, actual_demand)
        
        # Total reward = revenue - costs
        reward = revenue - ordering_cost - holding_cost - stockout_cost
        return reward
