# -*- coding: utf-8 -*-
"""Statistical analysis, hypothesis testing (H1–H5), and figure generation.

Strictly follows the proposal evaluation methods. Supports three anchor
conditions (low/high/none) and the 2×2 cost‑paired design.
"""

import json
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
import config
from utils import calculate_kl_divergence

warnings.filterwarnings('ignore')

def load_clean_data():
    """Load cleaned CSV and add a boolean column indicating anchor presence."""
    if not os.path.exists(config.CLEAN_OUTPUT):
        raise FileNotFoundError(f"Cleaned data not found: {config.CLEAN_OUTPUT}")
    df = pd.read_csv(config.CLEAN_OUTPUT)
    df['has_anchor'] = df['anchor_type'].notna()
    return df

def test_h1(df):
    """Test H1: anchoring bias slope differs significantly from no‑anchor baseline.

    The test uses a linear regression with interaction term (true_delay × has_anchor).
    The hypothesis is supported if the interaction coefficient is significant (p < 0.05).

    Returns:
        dict: Contains H1 support flag, p‑value, and interaction coefficient.
    """
    df_reg = df.dropna(subset=['predicted_delay', 'true_delay']).copy()
    model = ols('predicted_delay ~ true_delay * has_anchor', data=df_reg).fit()
    
    interaction_keys = [
        'true_delay:has_anchor[T.True]',
        'has_anchor[T.True]:true_delay',
        'true_delay:has_anchor'
    ]
    
    p_val = 1.0
    coef = 0.0
    for key in interaction_keys:
        if key in model.pvalues:
            p_val = model.pvalues[key]
            coef = model.params[key]
            break
    
    supported = p_val < 0.05
    print(f"H1 (Bias Slope): interaction p={p_val:.4f}, coef={coef:.4f} | Supported: {'Yes' if supported else 'No'}")
    return {'H1': supported, 'p': p_val, 'coef': coef}

def test_h2_h3(df):
    """Test H2 and H3: effect of time cost and error cost on relative adjustment.

    Uses ANOVA on anchored trials: relative_adjustment ~ time_cost × error_cost.
    H2 (time cost): coefficient should be negative and significant.
    H3 (error cost): coefficient should be positive and significant.

    Returns:
        dict: Support flags for H2 and H3, plus p‑values and coefficients.
    """
    df_adj = df[df['has_anchor']].dropna(subset=['relative_adjustment']).copy()
    if len(df_adj) < 10:
        print("Warning: Insufficient anchored data for H2/H3 test.")
        return {'H2': False, 'H3': False}
    
    df_adj['tc'] = df_adj['time_cost'].map({'low': 0, 'high': 1})
    df_adj['ec'] = df_adj['error_cost'].map({'low': 0, 'high': 1})
    
    model = ols('relative_adjustment ~ C(tc) * C(ec)', data=df_adj).fit()
    aov = anova_lm(model, typ=2)
    
    tc_p = aov.loc['C(tc)', 'PR(>F)'] if 'C(tc)' in aov.index else 1.0
    ec_p = aov.loc['C(ec)', 'PR(>F)'] if 'C(ec)' in aov.index else 1.0
    tc_coef = model.params.get('C(tc)[T.1]', 0)
    ec_coef = model.params.get('C(ec)[T.1]', 0)
    
    h2 = tc_p < 0.05 and tc_coef < 0
    h3 = ec_p < 0.05 and ec_coef > 0
    
    print(f"H2 (Time Cost): p={tc_p:.4f}, coef={tc_coef:.3f} | Supported: {'Yes' if h2 else 'No'}")
    print(f"H3 (Error Cost): p={ec_p:.4f}, coef={ec_coef:.3f} | Supported: {'Yes' if h3 else 'No'}")
    return {'H2': h2, 'H3': h3, 'tc_p': tc_p, 'ec_p': ec_p, 'tc_coef': tc_coef, 'ec_coef': ec_coef}

def test_h4():
    """Test H4: consistency between LLM prior and true distribution (KL < 0.3 for ≥3 of 4 distributions).

    Reads the summary file from prior elicitation experiment. Supported if at least
    three of the four KL divergences are below 0.3.

    Returns:
        dict: Support flag and list of KL values.
    """
    summary_path = os.path.join(config.OUTPUT_DIR, "prior_elicitation_summary.json")
    if not os.path.exists(summary_path):
        print("Warning: H4 summary file not found, skipping H4 test.")
        return {'H4': False}
        
    with open(summary_path, 'r') as f:
        data = json.load(f)
        
    kls = [d['kl_divergence'] for d in data['distributions']]
    
    supported = sum(k < 0.3 for k in kls) >= 3
    print(f"H4 (KL Prior): KLs={[round(k, 4) for k in kls]} | Supported (3 of the KLs <0.3): {'Yes' if supported else 'No'}")
    return {'H4': supported, 'kl_values': kls}

def test_h5(df):
    """Test H5: reasoning effort (latency) increases with error cost and decreases with time cost.

    Uses ANOVA on total_latency ~ time_cost × error_cost, filtering outliers (<0.1s or >30s)
    to remove network noise. Supported if either cost factor has a significant main effect.

    Returns:
        dict: Support flag, and p‑values for time and error costs.
    """
    df_effort = df.dropna(subset=['total_latency']).copy()
    df_effort = df_effort[(df_effort['total_latency'] >= 0.1) & (df_effort['total_latency'] <= 30.0)]
    
    if len(df_effort) < 10:
        print("Warning: Insufficient data for H5 after filtering outliers.")
        return {'H5': False}
    
    df_effort['tc'] = df_effort['time_cost'].map({'low': 0, 'high': 1})
    df_effort['ec'] = df_effort['error_cost'].map({'low': 0, 'high': 1})
    
    model = ols('total_latency ~ C(tc) * C(ec)', data=df_effort).fit()
    aov = anova_lm(model, typ=2)
    
    tc_p = aov.loc['C(tc)', 'PR(>F)'] if 'C(tc)' in aov.index else 1.0
    ec_p = aov.loc['C(ec)', 'PR(>F)'] if 'C(ec)' in aov.index else 1.0
    
    supported = tc_p < 0.05 or ec_p < 0.05
    print(f"H5 (Latency Effort): Time p={tc_p:.4f}, Error p={ec_p:.4f} | Supported: {'Yes' if supported else 'No'}")
    return {'H5': supported, 'tc_p': tc_p, 'ec_p': ec_p}

def generate_figures(df):
    """Generate core figures for the paper and save them to the figures/ subdirectory."""
    out_dir = os.path.join(config.OUTPUT_DIR, "figures")
    os.makedirs(out_dir, exist_ok=True)
    
    # Figure 1: Bias vs True Delay (anchored conditions only)
    plt.figure(figsize=(6, 4))
    anchored = df[df['has_anchor']].dropna(subset=['anchoring_bias', 'true_delay'])
    if len(anchored) > 2:
        sns.regplot(data=anchored, x='true_delay', y='anchoring_bias', 
                   scatter_kws={'alpha': 0.5}, line_kws={'color': 'red'})
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        plt.xlabel('True Delay (min)')
        plt.ylabel('Anchoring Bias (min)')
        plt.title('Figure 1: Anchoring Bias vs True Delay')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "fig1_bias_vs_true.png"), dpi=300)
    plt.close()
    
    # Figure 2: Adjustment by Cost Condition
    plt.figure(figsize=(6, 4))
    df_adj = df[df['has_anchor']].dropna(subset=['relative_adjustment']).copy()
    if len(df_adj) > 0:
        df_adj['condition'] = df_adj['time_cost'] + "_" + df_adj['error_cost']
        sns.barplot(data=df_adj, x='condition', y='relative_adjustment', 
                   errorbar='ci', capsize=0.1, palette='viridis')
        plt.axhline(0, color='gray', linestyle=':', linewidth=0.5)
        plt.axhline(1, color='gray', linestyle=':', linewidth=0.5)
        plt.ylabel('Relative Adjustment')
        plt.xlabel('Cost Condition')
        plt.title('Figure 2: Adjustment by Cost Condition')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "fig2_adjustment_by_cost.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 3: KL divergence by distribution (H4)
    summary_path = os.path.join(config.OUTPUT_DIR, "prior_elicitation_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, 'r') as f:
            data = json.load(f)
        kls = [d['kl_divergence'] for d in data['distributions']]
        dist_ids = [d['dist_id'] for d in data['distributions']]
        
        plt.figure(figsize=(5, 4))
        bars = plt.bar(dist_ids, kls, color=['green' if k < 0.2 else 'red' for k in kls])
        plt.axhline(0.2, color='blue', linestyle='--', label='Threshold (0.2)')
        plt.xlabel('Distribution')
        plt.ylabel('KL Divergence')
        plt.title('Figure 3: H4 - KL by Distribution')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "fig3_kl_by_dist.png"), dpi=300)
        plt.close()
    
    print("Figures saved to figures/")

def run_full_analysis():
    """Execute the complete analysis pipeline: load data, test H1–H5, generate figures."""
    print("="*60)
    print("Starting full analysis pipeline (v7)")
    print("="*60)
    
    df = load_clean_data()
    results = {}
    
    print("\n[Hypothesis Tests]")
    print("-"*40)
    results.update(test_h1(df))
    results.update(test_h2_h3(df))
    results.update(test_h4())
    results.update(test_h5(df))
    
    # Map to outcomes O1–O4 based on proposal criteria
    h = results
    if all([h.get('H1', False), h.get('H2', False), h.get('H3', False), 
            h.get('H4', False), h.get('H5', False)]):
        outcome = "O1"  # All supported
    elif h.get('H1', False) and h.get('H2', False) and h.get('H3', False):
        outcome = "O2"  # Anchoring + cost effects supported
    elif h.get('H4', False) and h.get('H5', False):
        outcome = "O3"  # Prior consistency + effort effects supported
    else:
        outcome = "O4"  # Default: mixed/null results
    
    results['outcome'] = outcome
    
    print("\n" + "="*60)
    print(f"Final outcome mapping: {outcome}")
    print("="*60)
    
    # Save results to JSON (exclude large fields like kl_values)
    out_path = os.path.join(config.OUTPUT_DIR, "analysis_results.json")
    save_results = {k: v for k, v in results.items() 
                   if k not in ['kl_values'] and not isinstance(v, (list, np.ndarray))}
    
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(save_results, f, indent=2, default=str)
    
    # Generate figures
    generate_figures(df)
    
    print("\nAnalysis complete! Results saved to:")
    print(f"  - {out_path}")
    print(f"  - {config.OUTPUT_DIR}/figures/")

if __name__ == "__main__":
    config.ensure_output_dir()
    run_full_analysis()