import torch
import os
import numpy as np
from torch.distributions import Normal
import matplotlib.pyplot as plt
from data_pipeline import get_saas_metrics
from environment import PricingEnv
from models import PPOAgent

def run_training():
    print("Initializing RL Pricing Engine...")
    
    # 1. Setup project directories
    os.makedirs('data/checkpoints', exist_ok=True)
    
    # 2. Get data and save a documentation snapshot
    df = get_saas_metrics()
    df.head(100).to_csv('data/sample_metrics.csv', index=False)
    print("Data snapshot saved to data/sample_metrics.csv")
    
    # 3. Initialize Environment and Agent
    env = PricingEnv(df)
    agent = PPOAgent(env.state_dim, env.action_dim)
    
    rewards_history = []
    smoothed_history = []
    window_size = 10
    total_epochs = 200 # Increased epochs for better convergence visibility
    
    # 4. Training Loop
    print(f"Starting training for {total_epochs} epochs...")
    for epoch in range(total_epochs):
        state = env.reset()
        
        # Policy Forward Pass
        mu, sigma, val = agent.policy(state)
        dist = Normal(mu, sigma)
        action = dist.sample()
        
        # Environment Interaction
        next_state, reward, churn_prob = env.step(action.item())
        
        # Advantage Calculation
        _, _, next_val = agent.policy(next_state)
        advantage = reward + 0.99 * next_val.detach() - val.detach()
        
        # Optimization Step
        log_prob = dist.log_prob(action)
        loss = agent.compute_loss(log_prob, log_prob.detach(), advantage, churn_prob)
        
        agent.optimizer.zero_grad()
        loss.backward()
        agent.optimizer.step()
        
        # Metrics Tracking
        rewards_history.append(reward.item())
        
        # Calculate Moving Average (the "red line")
        if len(rewards_history) >= window_size:
            avg = np.mean(rewards_history[-window_size:])
            smoothed_history.append(avg)
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch:03d} | Reward: {reward.item():6.2f} | Churn: {churn_prob.item():.4f}")

    # 5. Save the final model weights
    torch.save(agent.policy.state_dict(), 'data/checkpoints/final_model.pth')
    print("Training Complete. Model saved to data/checkpoints/final_model.pth")

    # 6. Final Visualization
    plt.figure(figsize=(12, 6))
    
    # Plot Raw Data (faded blue)
    plt.plot(rewards_history, alpha=0.3, color='blue', label="Raw Reward (Exploration)")
    
    # Plot Moving Average (solid red)
    plt.plot(range(window_size - 1, total_epochs), smoothed_history, 
             color='red', linewidth=2.5, label=f"Moving Average ({window_size} epoch window)")
    
    plt.title("SaaS Revenue Optimization Learning Curve", fontsize=14)
    plt.xlabel("Training Epoch", fontsize=12)
    plt.ylabel("Net Reward (Revenue - Churn Penalty)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    # Save the plot for the repo/application
    plt.savefig('learning_curve.png')
    print("Learning curve plot saved as learning_curve.png")
    plt.show()

if __name__ == "__main__":
    run_training()