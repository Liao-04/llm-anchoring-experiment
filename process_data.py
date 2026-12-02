# -*- coding: utf-8 -*-
"""Data cleaning and formatting for the time prediction experiment.

This script converts raw JSONL trial data into a clean CSV file with derived
metrics: anchoring bias and relative adjustment. Supports three anchor
conditions (low, high, none) and negative delays.
"""

import json
import os
import pandas as pd
from utils import clean_time_response, calculate_delay, calculate_anchoring_bias, calculate_relative_adjustment
import config

def process_main_experiment():
    """Load raw JSONL, clean responses, compute metrics, and save to CSV.

    Returns:
        pd.DataFrame: Cleaned data (also saved to config.CLEAN_OUTPUT).
    """
    print("="*60)
    print("Starting main experiment data cleaning (v6)")
    print("="*60)
    
    raw_path = config.RAW_OUTPUT
    clean_path = config.CLEAN_OUTPUT
    
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data not found: {raw_path}")
        
    clean_rows = []
    parse_failures = 0
    
    # REMOVED: Inline comment "# Clean prediction time" - the code is self-explanatory.
    with open(raw_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            trial = json.loads(line)
            
            pred_time = clean_time_response(trial.get('step2_response', ''))
            if not pred_time:
                parse_failures += 1
                continue
                
            true_delay = trial['true_delay']
            pred_delay = calculate_delay("8:01", pred_time)
            anchor_type = trial.get('anchor_type')
            anchor_time = trial.get('anchor_time')
            
            # Convert anchor to delay minutes (if anchor exists)
            anchor_delay = calculate_delay("8:01", anchor_time) if anchor_time else None
            
            # Anchoring bias: always calculated; relative adjustment: only for anchored trials
            bias = calculate_anchoring_bias(pred_delay, true_delay, anchor_delay)
            adj = calculate_relative_adjustment(pred_delay, anchor_delay, true_delay) if anchor_delay is not None else None
            
            clean_rows.append({
                'repetition': trial['repetition'],
                'dist_id': trial['dist_id'],
                'time_cost': trial['time_cost'],
                'error_cost': trial['error_cost'],
                'anchor_type': anchor_type,
                'true_delay': true_delay,
                'predicted_delay': pred_delay,
                'anchoring_bias': bias,
                'relative_adjustment': adj,
                'total_tokens': trial.get('total_tokens', 0),
                'total_latency': trial.get('total_latency', 0.0),
                'step1_tokens': trial.get('step1_tokens', 0),
                'step2_tokens': trial.get('step2_tokens', 0),
                'step1_latency': trial.get('step1_latency', 0.0),
                'step2_latency': trial.get('step2_latency', 0.0),
                'parse_success': True
            })
            
    if not clean_rows:
        print("No valid data to clean.")
        return pd.DataFrame()
        
    df = pd.DataFrame(clean_rows)
    df.to_csv(clean_path, index=False)
    
    print(f"Successfully cleaned {len(df)} trials")
    print(f"Parsing failures: {parse_failures}")
    print(f"Saved to: {clean_path}")
    print(f"Anchor distribution:\n{df['anchor_type'].value_counts()}")
    return df

if __name__ == "__main__":
    config.ensure_output_dir()
    process_main_experiment()