import numpy as np
import pandas as pd

def get_saas_metrics(n_samples=1000):
    """
    Simulates a data pipeline. 
    In production, this would be replaced with a PostgreSQL/Snowflake connector.
    """
    np.random.seed(42)
    data = {
        'current_price': np.random.uniform(10, 100, n_samples),
        'usage_intensity': np.random.uniform(0, 1, n_samples),
        'user_tenure': np.random.randint(1, 24, n_samples),
        'competitor_price': np.random.uniform(15, 90, n_samples)
    }
    return pd.DataFrame(data)