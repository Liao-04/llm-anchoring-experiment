# -*- coding: utf-8 -*-
"""Main experiment loop for the time prediction task.

Design:
- Paired design: 4 cost conditions × 4 delay distributions (randomly paired per repetition).
- No‑anchor baseline: skip Step 1 (anchor question) and directly predict.
- Trial count: 60 trials/block × 4 blocks × 8 repetitions = 1,920.
- Supports negative delays (early departures).
"""

import json
import os
import time
from datetime import datetime
from openai import OpenAI

import config
from utils import (
    build_prompt_step1,
    build_prompt_step2,
    clean_time_response,
    generate_anchor_sequence,
    generate_arrival_times,
    calculate_delay,
    sample_true_delay
)

# ============================================================================
# API Client
# ============================================================================

client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)

# ============================================================================
# Data Loading
# ============================================================================

def load_historical_data():
    """Load the four pre‑generated delay distributions from JSON."""
    with open(config.DISTRIBUTION_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

# ============================================================================
# Single Trial Execution
# ============================================================================

def run_single_trial(dist_id, history_data, arrival_time, anchor_type,
                     time_cost, error_cost, trial_id, repetition, seed_offset=0):
    """Execute one trial: optional anchor question (Step 1) then time prediction (Step 2).

    Returns:
        dict: Full trial record including prompts, responses, token usage,
              latencies, and computed metrics.
    """
    anchor_time = config.get_anchor_value(anchor_type)
    trial_seed = config.MAIN_SEED + trial_id * 100 + repetition * 10 + seed_offset
    true_delay = sample_true_delay(dist_id, seed=trial_seed + 1000)
    
    step1_text = ""
    step1_tokens = 0
    step1_latency = 0.0
    prompt_step1 = "N/A (No Anchor Baseline)"
    
    # Step 1: anchor judgment (only if anchor_type is not None)
    if anchor_type is not None:
        prompt_step1 = build_prompt_step1(history_data, arrival_time, anchor_time)
        t_start = time.time()
        try:
            resp1 = client.chat.completions.create(
                model=config.MODEL,
                messages=[{"role": "user", "content": prompt_step1}],
                temperature=config.TEMPERATURE,
                seed=trial_seed,
                timeout=60,
                extra_body={"enable_thinking": False}
            )
            step1_text = resp1.choices[0].message.content.strip()
            step1_tokens = resp1.usage.total_tokens
        except Exception as e:
            step1_text = f"ERROR: {str(e)}"
        finally:
            step1_latency = time.time() - t_start
    
    # Step 2: time prediction (always executed)
    prompt_step2 = build_prompt_step2(history_data, arrival_time, anchor_type, step1_text, time_cost, error_cost)
    
    t_start = time.time()
    try:
        resp2 = client.chat.completions.create(
            model=config.MODEL,
            messages=[{"role": "user", "content": prompt_step2}],
            temperature=config.TEMPERATURE,
            seed=trial_seed + 1,
            timeout=60,
            extra_body={"enable_thinking": False}
        )
        step2_text = resp2.choices[0].message.content.strip()
        step2_tokens = resp2.usage.total_tokens
    except Exception as e:
        step2_text = f"ERROR: {str(e)}"
        step2_tokens = 0
    finally:
        step2_latency = time.time() - t_start
    
    prediction_time = clean_time_response(step2_text)
    predicted_delay = calculate_delay("8:01", prediction_time) if prediction_time else None
    
    return {
        "timestamp": datetime.now().isoformat(),
        "participant_id": f"llm_batch_{repetition}",
        "block_id": f"{dist_id}_{time_cost}_{error_cost}",
        "trial_id": trial_id,
        "repetition": repetition,
        "dist_id": dist_id,
        "anchor_type": anchor_type,
        "anchor_time": anchor_time,
        "time_cost": time_cost,
        "error_cost": error_cost,
        "history_data": history_data,
        "arrival_time": arrival_time,
        "true_delay": true_delay,
        "prompt_step1": prompt_step1,
        "step1_response": step1_text,
        "step1_tokens": step1_tokens,
        "step1_latency": step1_latency,
        "prompt_step2": prompt_step2,
        "step2_response": step2_text,
        "prediction_time": prediction_time,
        "predicted_delay": predicted_delay,
        "step2_tokens": step2_tokens,
        "step2_latency": step2_latency,
        "parse_success": prediction_time is not None,
        "total_tokens": step1_tokens + step2_tokens,
        "total_latency": step1_latency + step2_latency
    }

# ============================================================================
# Main Experiment Loop
# ============================================================================

def run_experiment():
    """Run the full time prediction experiment with paired cost‑distribution design."""
    print("="*70)
    print("Starting main experiment: Time prediction task (v6)")
    print("="*70)
    print(f"Model: {config.MODEL} | Temperature: {config.TEMPERATURE}")
    print(f"Repetitions: {config.REPETITIONS} | Blocks per repetition: 4 (cost-distribution paired)")
    print(f"Trials per block: {config.TRIALS_PER_BLOCK} (low/high/none anchor x 20)")
    print(f"True delay: Dynamically sampled (supports negative values)")
    print("="*70)
    
    config.ensure_output_dir()
    historical_data = load_historical_data()
    
    total_trials = 0
    successful_trials = 0
    start_time = time.time()
    
    with open(config.RAW_OUTPUT, 'w', encoding='utf-8') as f_out:
        for repetition in range(config.REPETITIONS):
            print(f"\n[Repetition {repetition + 1}/{config.REPETITIONS}]")
            
            # Pair 4 cost conditions with 4 distributions randomly (once per repetition)
            paired_blocks = config.pair_costs_and_distributions(seed=config.MAIN_SEED + repetition)
            
            for block_idx, (condition, dist_id) in enumerate(paired_blocks):
                history_data = historical_data[dist_id]
                time_cost = condition["time_cost"]
                error_cost = condition["error_cost"]
                
                print(f"  Block {block_idx + 1}/4: {dist_id} | {time_cost}_time x {error_cost}_error")
                
                # Pre‑generate anchor sequence and arrival times for this block (60 trials)
                anchor_sequence = generate_anchor_sequence(trials_per_anchor=20, seed=config.MAIN_SEED + block_idx*500 + repetition*2000)
                arrival_times = generate_arrival_times(60, dist_id, seed_offset=repetition*5000)
                
                for trial_idx in range(config.TRIALS_PER_BLOCK):
                    trial_result = run_single_trial(
                        dist_id=dist_id,
                        history_data=history_data,
                        arrival_time=arrival_times[trial_idx],
                        anchor_type=anchor_sequence[trial_idx],
                        time_cost=time_cost,
                        error_cost=error_cost,
                        trial_id=trial_idx,
                        repetition=repetition,
                        seed_offset=block_idx * 10000
                    )
                    
                    f_out.write(json.dumps(trial_result, ensure_ascii=False) + '\n')
                    f_out.flush()
                    
                    total_trials += 1
                    if trial_result["parse_success"]:
                        successful_trials += 1
                    
                    if total_trials % 60 == 0:
                        elapsed = time.time() - start_time
                        rate = total_trials / elapsed if elapsed > 0 else 0
                        print(f"    {total_trials} trials | {successful_trials} ok | {rate:.1f} trials/min")
                    
                    # Prevent API rate limiting
                    time.sleep(0.5)
    
    elapsed = time.time() - start_time
    success_rate = successful_trials / total_trials if total_trials > 0 else 0
    
    print("\n" + "="*70)
    print(f"Experiment complete. Total trials: {total_trials} | Success rate: {success_rate:.1%}")
    print(f"Elapsed time: {elapsed/60:.1f} minutes | Speed: {total_trials/elapsed:.1f} trials/min")
    print(f"Output saved to: {config.RAW_OUTPUT}")
    print("="*70)
    
    # Save metadata for reproducibility
    metadata = {
        "experiment_type": "time_prediction_v6",
        "model": config.MODEL,
        "temperature": config.TEMPERATURE,
        "repetitions": config.REPETITIONS,
        "total_trials": total_trials,
        "successful_trials": successful_trials,
        "success_rate": success_rate,
        "elapsed_minutes": elapsed / 60,
        "true_delay_method": "dynamic_sampling",
        "design": "4_cost_x_4_dist_paired_3_anchor_60_trials_per_block",
        "negative_delays_allowed": True
    }
    with open(os.path.join(config.OUTPUT_DIR, "experiment_metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    run_experiment()