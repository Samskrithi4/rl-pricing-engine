# RL Pricing Engine

A modular Reinforcement Learning engine built in PyTorch to optimize SaaS pricing dynamics while minimizing user churn via custom PPO loss functions.

## The Problem

Standard dynamic pricing models often over-optimize for short-term revenue, leading to "sticker shock" and high churn. I built this to see if a PPO (Proximal Policy Optimization) agent could learn a "sweet spot" that balances aggressive revenue capture with long-term user retention.

## Technical Highlights

- **Custom PPO Loss:** Implements a quadratic churn penalty to maintain numerical stability during gradient descent.

- **Actor-Critic Architecture:** Uses a shared feature extractor with separate heads for price delta suggestions and state-value estimation.

- **Modular Pipeline:** Separates the environment physics (churn logic) from the data ingestion and model training for better maintainability.

## Results

The agent successfully learned to avoid "death spirals" (where high prices trigger massive churn penalties). In the learning curve below, you can see a significant early failure (epoch 5) followed by a rapid recovery as the agent converged on a stable, revenue-positive strategy.

![Learning Curve](learning_curve.png)

## Quick Start

1. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2. Run training:
    ```bash
    python main.py
    ```

3. Evaluate the latest checkpoint:
    ```bash
    python scripts/evaluate.py
    ```

## Repo Structure

- `data_pipeline.py`: Synthetic SaaS metric generator (simulating a PG pipeline).

- `environment.py`: The "physics" of the pricing/churn tradeoff.

- `models.py`: PyTorch implementation of the Actor-Critic network and PPO logic.

- `main.py`: Training loop and telemetry visualization.