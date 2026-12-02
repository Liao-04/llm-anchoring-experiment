Bus Delay Prediction Experiment with LLMs
This repository contains the code for a large‑scale behavioral experiment investigating anchoring effects, cost‑based adjustments, and prior probability elicitation in large language models (LLMs) using a bus delay prediction task.

The experiment uses a paired design (4 cost conditions × 4 delay distributions) and supports three anchor types (low anchor, high anchor, no anchor). All code is written in Python and uses the OpenAI‑compatible API (tested with Qwen models).

## Results at a glance

- 1,920 trials (4 cost conditions × 4 delay distributions × 3 anchor types × 8 repetitions), plus 200 prior-elicitation calls
- Parse success: 1,920 / 1,920 (100%); API errors: 0
- Mean response latency: 2.05 s (median 1.56 s)
- H4 (prior distribution alignment) and H5 (reasoning effort increases with error cost, p = 0.023) supported
- H1–H3 (behavioural anchoring) not supported (p = 0.846) — reported as a process–behaviour dissociation
### Results

![Anchoring bias vs true delay](data/figures/fig1_bias_vs_true.png)

*Bias as a function of the true delay, by cost condition.*

![Adjustment by cost](data/figures/fig2_adjustment_by_cost.png)

*Relative adjustment (slope β) across the four cost conditions.*

![KL divergence by distribution](data/figures/fig3_kl_by_dist.png)

*KL divergence between the model's elicited prior and the true distribution.*

## My contribution

This repository was developed as part of a research project with co-authors.
**All technical components were designed and implemented by Liao Xu:**

- Experimental design: 2×2 cost manipulation, anchor values, four delay distributions, and the paired cost–distribution assignment
- Prompt design for both the two-step anchoring task and the prior elicitation
- Implementation: `run_experiment.py`, `run_prior_elicitation.py`, `utils.py`, `config.py`, `process_data.py`, `analyze_results.py`
- Per-trial logging design (prompts, responses, token counts, latency, parse success)
- Statistical analysis (regression slope estimation, anchoring bias, KL divergence, hypothesis tests H1–H5)
- Mapping between the implementation and the theoretical predictions

Co-authors contributed to the theoretical discussion and the manuscript.

## Design notes

- **JSONL for per-trial output**: each trial is written as one JSON line, so a run can be inspected or re-analysed trial by trial without loading the whole dataset.
- **Centralised config and fixed seeds**: all parameters live in `config.py`, and `MAIN_SEED` / `PRIOR_SEED` are fixed so that data generation and prompt/condition assignment are reproducible.
- **Failures are logged, not hidden**: API calls are wrapped in `try/except`, and every exception is recorded together with its latency; failed trials are flagged via `parse_success` and excluded during analysis.
- **Known limitation**: there is no retry/backoff (only a fixed 0.5 s sleep between calls), and the raw log is opened in write mode, so an interrupted run cannot be resumed. With 0 errors observed this did not affect the results, but both would be fixed in a rewrite.

Table of Contents
Overview

Experiment Design

Project Structure

Setup & Installation

Data Preparation

Running the Experiments

Data Processing & Analysis

Hypotheses Tested

Outputs

Customisation

Notes

Overview
The study investigates how LLMs adjust their predictions under:

Anchoring (low anchor 8:04, high anchor 8:24, or no anchor).

Cost conditions (time cost low/high × error cost low/high).

Four underlying delay distributions (differing in variance, derived from a Pearson III distribution with mean ~2.17 min).

Two main experiments are implemented:

Main experiment – Time prediction task (run_experiment.py).
Each trial presents historical bus departure times and asks the LLM to predict the next departure time. Optional anchor question precedes the prediction. Cost instructions modify the prompt.

Prior elicitation experiment – H4 hypothesis (run_prior_elicitation.py).
The LLM estimates the full probability mass function (PMF) of delays over predefined bins, in a single API call per distribution/repetition (batch PMF estimation). Results are compared to true distributions via KL divergence.

Experiment Design
Parameter	Value
Anchor types	low (8:04), high (8:24), none
Cost conditions	2 (time: low/high) × 2 (error: low/high) = 4
Delay distributions	4 distributions (dist_0 … dist_3) with increasing variance
Trials per anchor	20 (hence 60 trials per block)
Repetitions	8
Total main trials	20 × 3 × 4 × 8 = 1,920
Prior elicitation reps	5 per distribution → 20 API calls (batched)
Project Structure
text
.
├── analyze_results.py          # Hypothesis testing (H1–H5) and figure generation
├── config.py                   # Central configuration (API keys, paths, parameters)
├── generate_historical_data.py # Generate historical_data.json (10 samples/distribution)
├── generate_prior.py           # Generate true PMFs (true_prior_generated_v2.json)
├── process_data.py             # Clean raw JSONL → CSV with derived metrics
├── run_experiment.py           # Main time‑prediction experiment loop
├── run_prior_elicitation.py    # Prior elicitation (batched PMF estimation)
├── utils.py                    # Helper functions: prompts, time conversion, KL, etc.
├── requirements.txt            # Python dependencies (see below)
├── historical_data.json        # Generated during data preparation
├── true_prior_generated_v2.json# Generated during data preparation
├── data/                       # Output directory (created automatically)
│   ├── raw_trials.jsonl        # Raw main experiment output
│   ├── clean_results.csv       # Cleaned main experiment data
│   ├── prior_elicitation.jsonl # Raw prior responses
│   ├── prior_elicitation_summary.json # Summarised prior results
│   ├── experiment_metadata.json# Metadata from main run
│   └── figures/                # Generated plots (fig1, fig2, fig3)
└── README.md
Setup & Installation
1. Create a virtual environment (recommended)
bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
# or venv\Scripts\activate  (Windows)
2. Install dependencies
bash
pip install -r requirements.txt
3. Set your API key
Edit config.py and replace API_KEY = "" with your valid API key.
You can also set an environment variable and modify config.py accordingly (optional).

python
API_KEY = "your-api-key-here"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"   # Example for Qwen
MODEL = "qwen3.5-27b"
Data Preparation
Before running the experiments, you need to generate the necessary input files.

Generate historical data (10 samples per distribution)
bash
python generate_historical_data.py
This creates historical_data.json used by both experiments.

Generate true prior PMFs (for H4)
bash
python generate_prior.py
This creates true_prior_generated_v2.json with 19 bins (-4_-2, -2_0, …, 30_32, 32_inf) and four distributions.

Running the Experiments
Main experiment (time prediction)
bash
python run_experiment.py
Runs 1,920 trials (8 repetitions × 4 blocks × 60 trials).

Saves raw output to data/raw_trials.jsonl.

After completion, metadata is written to data/experiment_metadata.json.

Note: The script includes a 0.5‑second sleep between API calls to avoid rate limits. Adjust time.sleep(0.5) if needed.

Prior elicitation experiment (H4)
bash
python run_prior_elicitation.py
Makes 20 batched API calls (4 distributions × 5 repetitions).

Outputs:

data/prior_elicitation.jsonl (raw responses)

data/prior_elicitation_summary.json (aggregated PMFs and KL divergences)

Data Processing & Analysis
After both experiments have run, process the raw main data and generate analysis results.

1. Clean the main experiment data
bash
python process_data.py
This reads data/raw_trials.jsonl, parses times, calculates anchoring bias and relative adjustment, and saves data/clean_results.csv.

2. Run statistical analysis & generate figures
bash
python analyze_results.py
This will:

Load data/clean_results.csv and data/prior_elicitation_summary.json

Perform hypothesis tests (H1–H5)

Produce figures in data/figures/

Save analysis summary to data/analysis_results.json

Hypotheses Tested
Hypothesis	Description	Test method
H1	Anchoring bias slope differs from no‑anchor baseline	Linear regression interaction true_delay × has_anchor
H2	Higher time cost reduces relative adjustment	ANOVA: relative_adjustment ~ time_cost * error_cost (coefficient negative)
H3	Higher error cost increases relative adjustment	Same ANOVA (coefficient positive)
H4	LLM prior PMF is consistent with true distribution (KL < 0.3 for ≥3 out of 4 distributions)	KL divergence on binned PMFs
H5	Reasoning effort (latency) changes with costs	ANOVA: total_latency ~ time_cost * error_cost (any main effect)
Outcome mapping (O1–O4) is also reported based on which hypotheses are supported.

Outputs
Main experiment
data/clean_results.csv – columns:
repetition, dist_id, time_cost, error_cost, anchor_type, true_delay, predicted_delay, anchoring_bias, relative_adjustment, total_tokens, total_latency, etc.

data/analysis_results.json – hypothesis test results and outcome classification.

Figures (in data/figures/)
fig1_bias_vs_true.png – Anchoring bias as a function of true delay.

fig2_adjustment_by_cost.png – Relative adjustment across the four cost conditions.

fig3_kl_by_dist.png – KL divergence for each distribution (H4).

Prior elicitation
prior_elicitation_summary.json – per‑distribution LLM‑averaged PMF and KL.

Customisation
You can modify experiment parameters in config.py:

TRIALS_PER_ANCHOR – number of trials per anchor type per block.

REPETITIONS – number of complete experiment repetitions.

TEMPERATURE – LLM sampling temperature (default 0.8).

COST_CONDITIONS – define or reorder cost pairs.

DISTRIBUTION_PATH – path to historical data file.

OUTPUT_DIR – directory for all outputs.

To change the anchor times, edit ANCHOR_LOW and ANCHOR_HIGH.

Notes
Negative delays (early departures) are fully supported throughout the pipeline.

The prior elicitation uses a batched PMF approach – the LLM outputs a JSON with probabilities for all bins at once. This reduces API calls and simplifies data processing.

If you encounter parsing errors in clean_time_response or clean_probability_distribution, check the LLM output format and adjust regular expressions if needed.

All random seeds are configurable (MAIN_SEED, PRIOR_SEED) to ensure reproducibility.