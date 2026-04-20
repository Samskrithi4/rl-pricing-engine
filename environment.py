import torch
import numpy as np

class PricingEnv:
    def __init__(self, data):
        self.data = data
        self.current_step = 0
        self.state_dim = 4
        self.action_dim = 1
        
    def reset(self):
        self.current_step = np.random.randint(0, len(self.data))
        return self._get_state()

    def _get_state(self):
        row = self.data.iloc[self.current_step]
        return torch.tensor(row.values, dtype=torch.float32)

    def step(self, action_delta):
        row = self.data.iloc[self.current_step]
        new_price = row['current_price'] * (1 + action_delta)
        
        # Churn Model: Higher price relative to competitors + Low usage = High Churn
        price_ratio = new_price / row['competitor_price']
        churn_prob = torch.sigmoid(torch.tensor(5.0 * (price_ratio - 1.2) - 2.0 * row['usage_intensity']))
        
        # Reward: Revenue adjusted by churn risk
        revenue = new_price * (1 - churn_prob)
        churn_penalty = churn_prob * 50 
        reward = revenue - churn_penalty
        
        self.current_step = np.random.randint(0, len(self.data))
        return self._get_state(), reward, churn_prob