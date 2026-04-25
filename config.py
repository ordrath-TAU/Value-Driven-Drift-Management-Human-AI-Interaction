# ==========================================
# config.py
# Defines baseline parameters, scenarios, and
# global constants for the simulations.
# ==========================================

import numpy as np

# --- 1. BASELINE SCENARIO ---
BASELINE_SCENARIO = {
    'scenario_name': 'Baseline Scenario',
    'ai_base_acc': 0.9,
    'ai_drift_acc': 0.75,
    'drift_start': 50,
    'human_prior_mean': 0.9,
    'human_prior_std': 0.1,
    'batch_size': 10,
    'total_steps': 200,
    'recency_factor': 0.5,
    'window_size': 30,
    'kl_threshold': 1,
    'num_mc_runs': 1000
}

# --- 2. SINGLE RUN PARAMS (For Figure 2) ---
# Extracted from the default ipywidgets values in the original notebook
SINGLE_RUN_PARAMS = {
    'base_acc': 0.9,
    'drift_acc': 0.70,
    'drift_start': 50,
    'total_steps': 200,
    'prior_mean': 0.9,
    'prior_std': 0.05,
    'recency_factor': 0.2,
    'window_size': 30,
    'batch_size': 5
}

# --- 3. MONTE CARLO EXPERIMENT SETTINGS ---
KL_VALUES = [1, 2, 3]
DRIFT_VALUES_PERCENTAGES = [89, 88, 87, 86, 85, 80, 79, 78, 77, 76, 75, 70, 65, 60, 55, 50, 40, 30, 20, 10]

# --- 4. OPTIMIZATION SETTINGS ---
FP_PENALTY_COST = 30.0
OPTIMIZATION_THRESHOLDS = np.linspace(0.1, 3.0, 30)
TARGET_SCENARIO_INDICES = [5, 11, 13]

def get_drift_scenarios():
    """Generates the list of drift magnitude scenarios based on the baseline."""
    scenarios = []
    for drift_val in DRIFT_VALUES_PERCENTAGES:
        new_scenario = BASELINE_SCENARIO.copy()
        new_scenario['scenario_name'] = f'Drift Magnitude {drift_val}%'
        new_scenario['ai_drift_acc'] = drift_val / 100.0
        new_scenario['num_mc_runs'] = 500  # As defined in original logic
        new_scenario['kl_threshold'] = 1
        scenarios.append(new_scenario)
    return scenarios
