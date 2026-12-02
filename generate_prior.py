# -*- coding: utf-8 -*-
"""Generate true probability mass functions (PMFs) for H4 testing.

This script creates `true_prior_generated_v2.json` containing four delay
distributions with increasing variance, based on Table 11 from a bus
punctuality study (GB 2007). The distributions are fitted using a Pearson III
(Gamma shift) model and discretised into 2‑minute bins from -4 to 32+ minutes.
Negative delays (early departures) are supported.
"""

import numpy as np
from scipy import stats
import json

# ============================================================================# Step 1: Empirical Data (Table 11 from GB 2007)
# ============================================================================
TABLE_11_DATA = [
    (-4, 0.06), (-2, 0.04), (-1, 0.12), (0, 0.15), (1, 0.13),
    (2, 0.15), (3, 0.04), (4, 0.08), (5, 0.05), (6, 0.06),
    (7, 0.04), (8, 0.01), (9, 0.01), (10, 0.02), (12, 0.04),
]

# ============================================================================
# Step 2: Moment Calculation from Table 11
# ============================================================================
def calculate_moments(data):
    """Calculate mean, variance, skewness from discrete distribution"""
    values = np.array([d[0] for d in data])
    probs = np.array([d[1] for d in data])
    
    mean = np.sum(values * probs)
    variance = np.sum((values - mean)**2 * probs)
    std = np.sqrt(variance)
    skew = np.sum(((values - mean) / std)**3 * probs)
    kurt = np.sum(((values - mean) / std)**4 * probs) - 3
    
    return {
        "mean": mean, "variance": variance, "std": std,
        "skewness": skew, "kurtosis": kurt
    }

# ============================================================================
# Step 3: Pearson III (Gamma) Fitting
# ============================================================================
def fit_pearson_iii(mean, skewness, variance):
    """Approximate a Pearson III distribution using a shifted Gamma.

    For positive skewness, shape k = (2/skewness)^2, scale theta = sqrt(variance/k),
    location loc = mean - k*theta.

    Returns:
        tuple: (k, theta, loc)
    """
    if skewness > 0:
        k = (2.0 / skewness) ** 2
    else:
        k = 4.0
    theta = np.sqrt(variance / k)
    loc = mean - k * theta
    return k, theta, loc

# ============================================================================
# Step 4: Generate Four Distributions with Varying Variance
# ============================================================================
def generate_four_distributions(base_moments, variance_scales=[0.5, 0.75, 1.0, 1.5]):
    """Create four PMFs by scaling the variance of the base distribution.

    The PMF is discretised into 2‑minute bins from -4 to 32 minutes, plus a
    right tail bin [32, +inf). Each distribution is fitted with a Pearson III
    model using the scaled variance.

    Args:
        base_moments: dict with keys 'mean', 'variance', 'skewness' from Table 11.
        variance_scales: list of multipliers applied to base_variance.

    Returns:
        dict: Mapping dist_id -> {variance_scale, mean, variance, skewness, pmf}
    """
    distributions = {}
    
    # Define PMF bins: 2-minute intervals from -4 to 32, plus right tail
    bin_edges = list(range(-4, 34, 2))  # [-4, -2, 0, ..., 30, 32]
    pmf_bins = []
    for i in range(len(bin_edges) - 1):
        pmf_bins.append((bin_edges[i], bin_edges[i+1]))
    pmf_bins.append((32, float('inf')))
    
    for i, scale in enumerate(variance_scales):
        dist_id = f"dist_{i}"
        new_variance = base_moments["variance"] * (scale ** 2)
        
        k, theta, loc = fit_pearson_iii(
            base_moments["mean"],
            base_moments["skewness"],
            new_variance
        )
        
        dist = stats.gamma(k, scale=theta, loc=loc)
        
        raw_pmf = {}
        for min_val, max_val in pmf_bins:
            if max_val == float('inf'):
                prob = 1.0 - dist.cdf(min_val)
            else:
                prob = dist.cdf(max_val) - dist.cdf(min_val)
            key = f"{int(min_val)}_{int(max_val)}" if max_val != float('inf') else f"{int(min_val)}_inf"
            raw_pmf[key] = prob
        
        # Renormalise to correct for floating‑point rounding
        total = sum(raw_pmf.values())
        if total > 1e-10:
            raw_pmf = {k: v/total for k, v in raw_pmf.items()}
        
        # Clip probabilities to [1e-10, 0.999] for numerical stability
        pmf_values = {k: round(max(min(v, 0.999), 1e-10), 4) for k, v in raw_pmf.items()}
        
        distributions[dist_id] = {
            "variance_scale": scale,
            "mean": base_moments["mean"],
            "variance": new_variance,
            "skewness": base_moments["skewness"],
            "pmf": pmf_values
        }
    
    return distributions

# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Compute moments, generate four PMFs, and save to true_prior_generated_v2.json."""
    print("="*70)
    print("Generating true PMF distribution for H4 testing")
    print("Bins: 2-minute intervals from -4 to 32+ minutes (19 bins total)")
    print("="*70)
    
    moments = calculate_moments(TABLE_11_DATA)
    distributions = generate_four_distributions(moments)
    
    print(f"\n[Step 1 & 2: Moment Parameters]")
    print(f"  Mean: {moments['mean']:.2f}, Std: {moments['std']:.2f}")
    
    print(f"\n[Step 3 & 4: 4 Distributions (PMF)]")
    for dist_id, dist_data in distributions.items():
        print(f"\n  {dist_id.upper()} (Variance Scale: {dist_data['variance_scale']}x)")
        print(f"    PMF Values (all bins):")
        for key, prob in dist_data["pmf"].items():
            print(f"      P({key} min) = {prob:.4f}")
        print(f"    Sum of PMF: {sum(dist_data['pmf'].values()):.4f}")
    
    output = {
        "source": "Table 11, Bus Punctuality Statistics GB 2007",
        "method": "Pearson III (Gamma shift) fit",
        "bin_interval_minutes": 2,
        "pmf_bins": list(distributions["dist_0"]["pmf"].keys()),
        "moments": moments,
        "four_distributions": distributions,
        "note": "Use 'four_distributions' for KL-divergence calculation. LLM estimates PMF directly."
    }
    
    with open("true_prior_generated_v2.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n[Step 5: Save Results]")
    print(f"  Saved to true_prior_generated_v2.json")
    print(f"  Total bins per distribution: {len(distributions['dist_0']['pmf'])}")
    print("\n" + "="*70)
    print("Generation complete!")
    print("="*70)

if __name__ == "__main__":
    main()