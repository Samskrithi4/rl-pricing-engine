import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.actor_mu = nn.Linear(64, action_dim)
        self.actor_sigma = nn.Linear(64, action_dim)
        self.critic = nn.Linear(64, 1)

    def forward(self, x):
        x = self.shared(x)
        # mu: Mean of the action distribution (mapped to -5% to +5% change)
        mu = torch.tanh(self.actor_mu(x)) * 0.05 
        # sigma: Standard deviation must be positive. F.softplus ensures this.
        sigma = F.softplus(self.actor_sigma(x)) + 1e-5
        return mu, sigma, self.critic(x)

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4):
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.clip_param = 0.2
        self.churn_coeff = 0.5 

    def compute_loss(self, log_probs, old_log_probs, advantages, churn_rates):
        """
        Custom PPO loss with Churn Penalty.
        Uses quadratic penalty for churn stability as discussed in the session.
        """
        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * advantages
        
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Quadratic Churn Penalty for numerical stability
        # Helps prevent exploding gradients as the agent explores pricing boundaries
        churn_penalty = (churn_rates ** 2).mean() * self.churn_coeff
        
        return policy_loss + churn_penalty