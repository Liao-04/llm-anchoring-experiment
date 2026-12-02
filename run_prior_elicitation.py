# -*- coding: utf-8 -*-
"""Prior elicitation experiment for H4 (batched PMF estimation).

This script implements the H4 hypothesis test: consistency between LLM prior
distribution and true delay distributions.

Method: Batched PMF estimation – the LLM estimates probabilities for ALL
predefined delay intervals in a single API call, returning a JSON object.
Negative delays (bins starting from -4) are supported.

Total API calls: 4 distributions × 5 repetitions = 20 (compared to 360 in v7).
"""

import json
import os
import time
from datetime import datetime
from openai import OpenAI

import config
from utils import build_prior_prompt, clean_probability_distribution, calculate_kl_divergence, normalize_bin_key

# ============================================================================
# API Client
# ============================================================================
client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)

# ============================================================================
# Data Loading
# ============================================================================
def load_historical_data():
    """Load the four pre-generated delay distributions from JSON file."""
    with open(config.DISTRIBUTION_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_true_prior_pmf():
    """Load true PMF distributions from generated JSON file."""
    prior_path = os.path.join(os.path.dirname(__file__), "true_prior_generated_v2.json")
    if not os.path.exists(prior_path):
        raise FileNotFoundError(f"{prior_path} not found. Please run generate_prior.py first.")
    with open(prior_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# ============================================================================
# Single Batched Query
# ============================================================================
def run_prior_query(dist_id, history_data, pmf_bins, repetition, seed_offset=0):
    """Execute one prior elicitation query for a given distribution.

    All probability intervals are requested in a single API call (batched).
    The LLM is expected to return a JSON object mapping bin keys to probabilities.

    Args:
        dist_id: Distribution identifier (e.g., 'dist_0').
        history_data: List of historical departure times (strings).
        pmf_bins: List of (min_delay, max_delay) tuples defining intervals.
        repetition: Repetition index (0‑based).
        seed_offset: Optional random seed offset.

    Returns:
        dict: Contains raw response text, parsed PMF (or None), token count,
              parse success flag, dist_id, and repetition.
    """
    dist_num = int(dist_id.split('_')[1]) if isinstance(dist_id, str) else 0
    seed_offset = int(seed_offset) if seed_offset is not None else 0
    
    trial_seed = config.PRIOR_SEED + dist_num * 100 + repetition + seed_offset
    trial_seed = int(abs(trial_seed))
    
    prompt = build_prior_prompt(history_data, pmf_bins)
    
    try:
        resp = client.chat.completions.create(
            model=config.MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.TEMPERATURE,
            seed=trial_seed,
            timeout=60,
            extra_body={"enable_thinking": False}
        )
        
        response_text = resp.choices[0].message.content.strip()
        llm_pmf = clean_probability_distribution(response_text)
        
        return {
            "response": response_text,
            "llm_pmf": llm_pmf,
            "tokens": resp.usage.total_tokens,
            "parse_success": llm_pmf is not None,
            "dist_id": dist_id,
            "repetition": repetition
        }
    except Exception as e:
        return {
            "response": f"ERROR: {e}",
            "llm_pmf": None,
            "tokens": 0,
            "parse_success": False,
            "dist_id": dist_id,
            "repetition": repetition
        }

# ============================================================================
# Main Experiment Loop
# ============================================================================
def run_prior_elicitation():
    """Run the full prior elicitation experiment across all four distributions."""
    print("="*70)
    print("Starting H4 prior elicitation experiment (v8 - Batched PMF)")
    print("="*70)
    print(f"Method: All intervals queried in ONE API call per repetition")
    print(f"Repetitions: {config.PRIOR_REPETITIONS} per distribution")
    print(f"Total API calls: 4 distributions x {config.PRIOR_REPETITIONS} reps = {4 * config.PRIOR_REPETITIONS}")
    print("="*70)
    
    config.ensure_output_dir()
    historical_data = load_historical_data()
    true_prior_data = load_true_prior_pmf()
    dist_ids = list(historical_data.keys())
    
    total_queries = 0
    all_results = []
    start_time = time.time()
    
    jsonl_path = config.PRIOR_OUTPUT.replace('.csv', '.jsonl')
    with open(jsonl_path, 'w', encoding='utf-8') as f_out:
        for dist_id in dist_ids:
            print(f"\n[{dist_id.upper()}]")
            
            # Retrieve true PMF and bin definitions for this distribution
            dist_data = true_prior_data.get("four_distributions", {}).get(dist_id, {})
            true_pmf_data = dist_data.get("pmf", {})
            
            # Extract bins from true PMF keys (e.g., "-4_-2", "0_2", "32_inf")
            pmf_bins = []
            for bin_key in true_pmf_data.keys():
                parts = bin_key.split('_')
                delay_min = int(parts[0])
                delay_max = float('inf') if parts[1] == 'inf' else int(parts[1])
                pmf_bins.append((delay_min, delay_max))
            
            if not pmf_bins:
                print(f"  Warning: No PMF data found for {dist_id}")
                continue
            
            print(f"  PMF bins: {len(pmf_bins)} intervals")
            
            dist_results = []
            aggregated_llm_pmf = {}
            
            for rep in range(config.PRIOR_REPETITIONS):
                seed_offset = int(dist_id.split('_')[1]) if '_' in dist_id else 0
                res = run_prior_query(dist_id, historical_data[dist_id], pmf_bins, rep, seed_offset=seed_offset)
                
                # Save raw response to JSONL
                f_out.write(json.dumps({
                    "dist_id": dist_id,
                    "repetition": rep,
                    "response": res["response"],
                    "parse_success": res["parse_success"],
                    "tokens": res["tokens"]
                }, ensure_ascii=False) + '\n')
                f_out.flush()
                
                if res["parse_success"] and res["llm_pmf"]:
                    # Aggregate probabilities across repetitions
                    for key, prob in res["llm_pmf"].items():
                        norm_key = normalize_bin_key(key)
                        if norm_key not in aggregated_llm_pmf:
                            aggregated_llm_pmf[norm_key] = []
                        aggregated_llm_pmf[norm_key].append(prob)
                    total_queries += 1
            
            # Calculate average probability for each bin
            for bin_key in true_pmf_data.keys():
                norm_key = normalize_bin_key(bin_key)
                reps = aggregated_llm_pmf.get(norm_key, [0.001])
                avg_p = max(min(sum(reps)/len(reps), 0.999), 0.001)
                true_prob = true_pmf_data.get(bin_key, 0.001)
                
                parts = bin_key.split('_')
                delay_min = int(parts[0])
                delay_max = float('inf') if parts[1] == 'inf' else int(parts[1])
                
                dist_results.append({
                    "bin_key": bin_key,
                    "delay_min": delay_min,
                    "delay_max": delay_max,
                    "elicited_prob_avg": avg_p,
                    "reps": reps,
                    "true_prob": true_prob
                })
                print(f"  P({delay_min}<=delay<{delay_max}) = {avg_p:.3f} (True: {true_prob:.3f})")
            
            # Build LLM PMF dictionary and normalise
            llm_pmf = {r["bin_key"]: r["elicited_prob_avg"] for r in dist_results}
            llm_sum = sum(llm_pmf.values())
            if llm_sum > 0:
                llm_pmf = {k: v/llm_sum for k, v in llm_pmf.items()}
            
            kl = calculate_kl_divergence(true_pmf_data, llm_pmf)
            print(f"  {dist_id} KL divergence = {kl:.4f}")
            
            all_results.append({
                "dist_id": dist_id,
                "bins": dist_results,
                "kl_divergence": kl
            })
            time.sleep(0.5)
    
    elapsed = (time.time() - start_time) / 60
    print("\n" + "="*70)
    print(f"H4 experiment complete. Total API calls: {total_queries} | Elapsed: {elapsed:.1f} minutes")
    print("="*70)
    
    summary = {
        "experiment_type": "prior_elicitation_pmf_v8",
        "model": config.MODEL,
        "method": "batched_pmf_estimation",
        "total_api_calls": total_queries,
        "elapsed_minutes": elapsed,
        "distributions": all_results,
        "timestamp": datetime.now().isoformat()
    }
    with open(os.path.join(config.OUTPUT_DIR, "prior_elicitation_summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    return summary

if __name__ == "__main__":
    run_prior_elicitation()