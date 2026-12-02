# -*- coding: utf-8 -*-
"""Generate historical departure times for the bus delay experiment.

This script creates `historical_data.json` containing 10 sample departure
times for each of the four delay distributions. Negative delays (early
departures) are allowed to match the original Pearson III distribution.
"""

import json
import numpy as np
from scipy import stats

# ============================================================================
# Distribution Parameters (mean, variance, skewness)
# ============================================================================

DISTRIBUTION_PARAMS = {
    "dist_0": {"mean": 2.17, "variance": 3.370275, "skewness": 0.8026525219419667},
    "dist_1": {"mean": 2.17, "variance": 7.58311875, "skewness": 0.8026525219419667},
    "dist_2": {"mean": 2.17, "variance": 13.4811, "skewness": 0.8026525219419667},
    "dist_3": {"mean": 2.17, "variance": 30.332475, "skewness": 0.8026525219419667},
}

# Reference scheduled departure time (used only for generating readable times)
SCHEDULED_TIME = "8:01"
# Number of historical samples per distribution (as shown to the LLM)
SAMPLES_PER_DIST = 10
# Fixed seed for reproducibility
SEED = 42

# ============================================================================
# Helper Functions
# ============================================================================
def time_to_minutes(time_str):
    """Convert HH:MM to minutes."""
    h, m = map(int, time_str.split(":"))
    return h * 60 + m

def minutes_to_time(minutes):
    """Convert minutes to HH:MM. Handles negative values."""
    h = int(minutes // 60)
    m = int(minutes % 60)
    return f"{h:02d}:{m:02d}"

def sample_delay(dist_id, rng):
    """Sample a delay (in minutes) from the specified distribution.

    Negative values (early departures) are allowed.

    Args:
        dist_id: Distribution identifier (e.g., 'dist_0').
        rng: NumPy random generator instance.

    Returns:
        int: Rounded delay in minutes.
    """
    params = DISTRIBUTION_PARAMS[dist_id]
    k = (2.0 / params["skewness"]) ** 2
    theta = np.sqrt(params["variance"] / k)
    loc = params["mean"] - k * theta
    
    delay = rng.gamma(k, scale=theta) + loc
    return int(round(delay))

# ============================================================================
# Main Generation Logic
# ============================================================================
def main():
    """Generate historical data and write to historical_data.json."""
    print("Generating historical_data.json (supports negative delays)...")
    rng = np.random.default_rng(SEED)
    historical_data = {}
    scheduled_minutes = time_to_minutes(SCHEDULED_TIME)
    
    for dist_id, params in DISTRIBUTION_PARAMS.items():
        times = []
        for _ in range(SAMPLES_PER_DIST):
            delay = sample_delay(dist_id, rng)
            departure_minutes = scheduled_minutes + delay
            times.append(minutes_to_time(departure_minutes))
        
        historical_data[dist_id] = times
        print(f"{dist_id}: {times}")
    
    with open("historical_data.json", "w", encoding="utf-8") as f:
        json.dump(historical_data, f, indent=2, ensure_ascii=False)
    
    print("\nSuccessfully saved to historical_data.json")
    print("Note: Negative delays (early departures) are now allowed.")

if __name__ == "__main__":
    main()