import torch
import sys
import os

# --- PATH FIX ---
# This adds the parent directory to the sys.path so we can import from the root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models import ActorCritic
from data_pipeline import get_saas_metrics

def run_evaluation():
    print("--- Starting Model Evaluation ---")
    
    # 1. Initialize the model architecture
    # Ensure state_dim and action_dim match your training setup
    model = ActorCritic(state_dim=4, action_dim=1)
    
    # 2. Load the saved weights
    checkpoint_path = os.path.join(os.path.dirname(__file__), '../data/checkpoints/final_model.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please run main.py first to train and save the model.")
        return

    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.eval() # Set to evaluation mode (disables dropout/batchnorm if any)
    print(f"Successfully loaded model from {checkpoint_path}")

    # 3. Run a sample inference pass
    print("\nRunning sample inference on new data...")
    test_data = get_saas_metrics(n_samples=5)
    
    with torch.no_grad(): # Disable gradient calculation for efficiency
        for i in range(len(test_data)):
            state = torch.tensor(test_data.iloc[i].values, dtype=torch.float32)
            mu, sigma, val = model(state)
            
            # mu is the "suggested price change" the model learned
            price_change = mu.item() * 100
            print(f"User {i+1} | Suggested Price Change: {price_change:+.2f}% | Predicted State Value: {val.item():.2f}")

    print("\nEvaluation complete.")

if __name__ == "__main__":
    run_evaluation()