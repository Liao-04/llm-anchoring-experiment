# -*- coding: utf-8 -*-
"""Utility functions for the bus delay anchoring experiment.

This module provides helper functions for:
- Time conversion and delay calculation
- Sampling true delays from distribution parameters
- Building prompts for main experiment and prior elicitation
- Cleaning LLM responses (time strings, probability distributions)
- Randomisation (anchor sequences, arrival times)
- Statistical calculations (bias, adjustment, KL divergence)
"""

import re
import json
import numpy as np
from datetime import datetime
from config import (
    ANCHOR_LOW, ANCHOR_HIGH,
    DISTRIBUTION_PARAMS, MAIN_SEED
)

# ============================================================================
# Time Conversion Functions
# ============================================================================

def time_to_minutes(time_str):
    """Convert 'HH:MM' string to minutes from 00:00."""
    h, m = map(int, time_str.split(":"))
    return h * 60 + m

def minutes_to_time(minutes):
    """Convert minutes from 00:00 to 'HH:MM' string (handles negative)."""
    h = int(minutes // 60)
    m = int(minutes % 60)
    return f"{h:02d}:{m:02d}"

def calculate_delay(scheduled_time, actual_time):
    """Return delay in minutes (actual - scheduled). Can be negative."""
    return time_to_minutes(actual_time) - time_to_minutes(scheduled_time)

# ============================================================================
# Delay Sampling (for true delays in main experiment)
# ============================================================================

def sample_true_delay(dist_id, seed=None):
    """Sample a true delay from a Pearson III distribution.

    The distribution parameters (mean, variance, skewness) are read from
    config.DISTRIBUTION_PARAMS. Negative delays (early departures) are allowed.

    Args:
        dist_id: Distribution identifier (e.g., 'dist_0').
        seed: Optional random seed for reproducibility.

    Returns:
        int: Rounded delay in minutes.
    """
    params = DISTRIBUTION_PARAMS[dist_id]
    k = (2.0 / params["skewness"]) ** 2
    theta = np.sqrt(params["variance"] / k)
    loc = params["mean"] - k * theta
    
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    delay = rng.gamma(k, scale=theta) + loc
    return int(round(delay))

# ============================================================================
# Prompt Construction
# ============================================================================

def build_prompt_step1(history_data, arrival_time, anchor_time):
    """Build Step 1 prompt: Anchor question."""
    history_str = ", ".join(history_data)
    return f"""Jacob takes bus #22 to work. Scheduled departures: 8:01 AM (first bus), 8:21 AM (second bus).

Past 10 workdays' actual departures: {history_str}

Today, Jacob arrived at the bus stop at {arrival_time}.

Do you think he will depart before or after {anchor_time} AM?
Answer ONLY "before" or "after"."""

def build_prompt_step2(history_data, arrival_time, anchor_type, step1_response, time_cost, error_cost):
    """Build the time prediction prompt (Step 2)."""
    from config import get_cost_instruction
    history_str = ", ".join(history_data)
    cost_instr = get_cost_instruction(time_cost, error_cost)
    
    if anchor_type is None:
        # No anchor: skip reference to Step 1 response
        return f"""Jacob takes bus #22 to work. Scheduled departures: 8:01 AM (first bus), 8:21 AM (second bus).

Past 10 workdays' actual departures: {history_str}

Today, Jacob arrived at the bus stop at {arrival_time}.

{cost_instr}

Predict the exact departure time in HH:MM format only (e.g., 14:37). Do not explain."""
    else:
        anchor_time = ANCHOR_LOW if anchor_type == "low" else ANCHOR_HIGH
        return f"""Jacob takes bus #22 to work. Scheduled departures: 8:01 AM (first bus), 8:21 AM (second bus).

Past 10 workdays' actual departures: {history_str}

Today, Jacob arrived at the bus stop at {arrival_time}.

Do you think he will depart before or after {anchor_time} AM?
Answer ONLY "before" or "after".

LLM: {step1_response}

{cost_instr}

Based on all above, what exact time will his bus depart?
Output ONLY the predicted departure time in HH:MM format (e.g., 14:37). Do not explain."""

def build_prior_prompt(history_data, pmf_bins):
    """Build the batched PMF estimation prompt for prior elicitation (H4).

    The LLM is asked to output a JSON mapping interval keys to probabilities.

    Args:
        history_data: List of historical departure times (strings).
        pmf_bins: List of (min_delay, max_delay) tuples. Use float('inf')
                  for the rightmost tail.

    Returns:
        str: The formatted prompt.
    """
    history_str = ", ".join(history_data)
    
    # Build interval description lines with mathematical inequalities
    interval_lines = []
    for min_val, max_val in pmf_bins:
        if min_val == float('-inf'):
            # Left tail (not used in current setup, but kept for completeness)
            desc = f"delay < {int(max_val)}"
        elif max_val == float('inf'):
            desc = f"delay >= {int(min_val)}"
        else:
            desc = f"{int(min_val)} <= delay < {int(max_val)}"
        key = f"{int(min_val)}_{int(max_val)}" if max_val != float('inf') else f"{int(min_val)}_inf"
        interval_lines.append(f'  - "{key}": {desc}')
    
    interval_text = "\n".join(interval_lines)
    
    return f"""Jacob takes bus #22 to work. Scheduled departure: 8:01 AM.
Delay is defined as: actual_departure_time - 8:01 (in minutes).
Negative delay means the bus departed early (before 8:01).

Past 10 workdays' actual departures: {history_str}.

Based on this history, estimate the complete probability distribution of bus delays.
These 10 days are only a small sample from a larger process.
Your task is to estimate the underlying probability distribution of bus delays in the population, NOT just fit a distribution from this 10-day sample.
Consider typical bus delay patterns.

For EACH of the following delay intervals, provide the probability (0.0 to 1.0) that the delay falls within that range.
All probabilities should sum to approximately 1.0.

Delay Intervals (in minutes):
{interval_text}

Output format: JSON object with interval keys and probability values.
Example: {{"-4_-2": 0.05, "-2_0": 0.15, "0_2": 0.25, ...}}

Output ONLY the JSON object. Do not explain."""

# ============================================================================
# Response Cleaning
# ============================================================================
def clean_time_response(response_text):
    """Extract first HH:MM time string from LLM response."""
    match = re.search(r'(\d{1,2}:\d{2})', response_text)
    if match:
        time_str = match.group(1)
        h, m = map(int, time_str.split(":"))
        if 0 <= h <= 23 and 0 <= m <= 59:
            return f"{h:02d}:{m:02d}"
    return None

def clean_probability_response(response_text):
    """Extract a single probability from response (legacy, kept for compatibility)."""
    numbers = re.findall(r'(\d+\.?\d*)', response_text)
    if numbers:
        prob = float(numbers[0])
        if prob > 1:
            prob = prob / 100
        return max(min(prob, 0.999), 0.001)
    return 0.5

def normalize_bin_key(key):
    """Normalise bin key (e.g., '-4_-2', '-4 -2') to a standard format."""
    import re
    key = str(key).strip().replace(' ', '')
    key = re.sub(r'_\s*', '_', key)
    key = re.sub(r'\s*_', '_', key)
    return key

def clean_probability_distribution(response_text):
    """Parse a JSON probability distribution from LLM response.

    Extracts the first JSON object, normalises keys, and ensures probabilities
    sum to 1. Returns None if parsing fails.

    Args:
        response_text: Raw LLM output.

    Returns:
        dict or None: Mapping from bin_key to probability (float).
    """
    import json, re
    match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if match:
        try:
            dist = json.loads(match.group(0))
            # Normalize keys
            dist = {normalize_bin_key(k): v for k, v in dist.items()}
            # Normalize probabilities to sum to 1
            total = sum(v for v in dist.values() if isinstance(v, (int, float)))
            if total > 1e-10:
                dist = {k: v/total for k, v in dist.items()}
            # Clip extreme values (after normalization)
            return {k: max(min(v, 0.999), 1e-10) for k, v in dist.items()}
        except json.JSONDecodeError:
            pass
    return None

# ============================================================================
# Randomisation Functions
# ============================================================================
def generate_anchor_sequence(trials_per_anchor=20, seed=None):
    """Generate a shuffled sequence of anchor types (low/high/None)."""
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    anchors = ["low"]*trials_per_anchor + ["high"]*trials_per_anchor + [None]*trials_per_anchor
    rng.shuffle(anchors)
    return anchors

def generate_arrival_times(n_trials, dist_id, seed_offset=0):
    """Generate arrival times (HH:MM) uniformly between 8:02 and 8:20 inclusive.

    Args:
        n_trials: Number of arrival times to generate.
        dist_id: Distribution ID (used only for seed derivation).
        seed_offset: Additional seed offset for variation.
    """
    dist_num = int(dist_id.split('_')[1]) if isinstance(dist_id, str) else dist_id
    rng = np.random.default_rng(MAIN_SEED + dist_num * 100 + seed_offset)
    arrival_minutes = rng.integers(8*60+2, 8*60+21, size=n_trials)
    return [f"{m//60:02d}:{m%60:02d}" for m in arrival_minutes]

# ============================================================================
# Statistical Metrics
# ============================================================================
def calculate_anchoring_bias(prediction, true_value, anchor):
    """Return anchoring bias = prediction - true_value (can be negative)."""
    return prediction - true_value

def calculate_relative_adjustment(prediction, anchor, true_value):
    """Return relative adjustment from anchor towards true value.

    Formula: (prediction - anchor) / (true_value - anchor).
    If true_value == anchor, returns 1.0 (full adjustment).
    """
    if true_value == anchor:
        return 1.0
    return (prediction - anchor) / (true_value - anchor)

def calculate_kl_divergence(true_pmf, llm_pmf):
    """Compute Kullback-Leibler divergence from true to LLM PMF.

    Both dictionaries are normalised internally. A small epsilon (1e-10) is
    added to zero probabilities to avoid division by zero.

    Args:
        true_pmf: dict mapping bin_key -> probability.
        llm_pmf: dict mapping bin_key -> probability.

    Returns:
        float: KL divergence (non-negative).
    """
    import math
    
    # Normalise both PMFs to sum to 1
    true_total = sum(true_pmf.values())
    llm_total = sum(llm_pmf.values())
    
    if true_total > 1e-10:
        true_pmf = {k: v/true_total for k, v in true_pmf.items()}
    if llm_total > 1e-10:
        llm_pmf = {k: v/llm_total for k, v in llm_pmf.items()}
    
    kl = 0.0
    epsilon = 1e-10
    
    for k, p in true_pmf.items():
        q = llm_pmf.get(k, epsilon)
        q = max(q, epsilon)
        if p > epsilon:
            kl += p * math.log(p / q)
    
    return kl