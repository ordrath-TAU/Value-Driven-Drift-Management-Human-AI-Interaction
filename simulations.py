# ==========================================
# simulations.py
# Houses Monte Carlo execution loops and
# data generation functions.
# ==========================================

import numpy as np
import pandas as pd
from models import DualMemoryObserver

def generate_dual_simulation_data(params):
    """Generates data for a single dual-memory simulation run (Figure 2)."""
    human = DualMemoryObserver(
        params['prior_mean'], params['prior_std'],
        params['window_size'], params['recency_factor']
    )

    steps, true_acc, batch_acc, global_pdfs = [], [], [], []
    kpi_trust, kpi_momentum = [], []
    x_axis = np.linspace(0, 1, 200)

    for t in range(0, params['total_steps'], params['batch_size']):
        current_acc = params['base_acc'] if t < params['drift_start'] else params['drift_acc']
        batch = np.random.binomial(n=1, p=current_acc, size=params['batch_size'])

        human.update(batch)

        steps.append(t)
        true_acc.append(current_acc)
        batch_acc.append(np.mean(batch))
        global_pdfs.append(human.get_global_pdf(x_axis))
        kpi_trust.append(human.get_trust_metric())
        kpi_momentum.append(human.get_momentum_metric(params['batch_size']))

    return {
        'steps': steps, 'true_acc': true_acc, 'batch_acc': batch_acc,
        'global_pdfs': global_pdfs, 'kpi_trust': kpi_trust, 'kpi_momentum': kpi_momentum,
        'drift_start': params['drift_start']
    }

def run_single_mc_simulation(scenario):
    """Runs a single simulation to find detection step based on KL threshold."""
    human = DualMemoryObserver(
        scenario['human_prior_mean'], scenario['human_prior_std'],
        scenario['window_size'], scenario['recency_factor']
    )
    detection_step = -1

    for t in range(0, scenario['total_steps'], scenario['batch_size']):
        current_acc = scenario['ai_base_acc'] if t < scenario['drift_start'] else scenario['ai_drift_acc']
        batch = np.random.binomial(n=1, p=current_acc, size=scenario['batch_size'])
        human.update(batch)

        if t >= scenario['drift_start'] and detection_step == -1:
            if human.get_trust_metric() < -scenario['kl_threshold']:
                detection_step = t
                break

    return detection_step

def run_mc_experiment(scenarios, kl_values):
    """Executes full MC analysis across all scenarios and KL values."""
    results = []

    for kl_val in kl_values:
        for scenario in scenarios:
            current_scenario = scenario.copy()
            current_scenario['kl_threshold'] = kl_val

            drift_severity = max(0, current_scenario['human_prior_mean'] - current_scenario['ai_drift_acc'])
            detection_times, run_costs = [], []
            num_detections = 0

            for _ in range(current_scenario['num_mc_runs']):
                detection_step = run_single_mc_simulation(current_scenario)

                if detection_step != -1:
                    num_detections += 1
                    detection_times.append(detection_step)
                    cost = drift_severity * (detection_step - current_scenario['drift_start'])
                else:
                    cost = drift_severity * (current_scenario['total_steps'] - current_scenario['drift_start'])
                run_costs.append(cost)

            percentage_detected = (num_detections / current_scenario['num_mc_runs']) * 100

            mean_response_time, std_response_time = np.nan, np.nan
            if detection_times:
                response_times_after_drift = [dt - current_scenario['drift_start'] for dt in detection_times]
                mean_response_time = np.mean(response_times_after_drift)
                std_response_time = np.std(response_times_after_drift)

            results.append({
                'scenario_name': current_scenario['scenario_name'],
                'kl_threshold': kl_val,
                'drift_severity': drift_severity,
                'percentage_detected': percentage_detected,
                'mean_response_time': mean_response_time,
                'std_response_time': std_response_time,
                'mean_cost': np.mean(run_costs),
                'std_cost': np.std(run_costs)
            })

    return pd.DataFrame(results)

def run_simulation_with_fp(scenario, threshold, fp_penalty_cost):
    """Simulation logic accounting for False Positive detection."""
    drift_severity = max(0, scenario['human_prior_mean'] - scenario['ai_drift_acc'])
    human = DualMemoryObserver(
        scenario['human_prior_mean'], scenario['human_prior_std'],
        scenario['window_size'], scenario['recency_factor']
    )

    for t in range(0, scenario['total_steps'], scenario['batch_size']):
        current_acc = scenario['ai_base_acc'] if t < scenario['drift_start'] else scenario['ai_drift_acc']
        batch = np.random.binomial(n=1, p=current_acc, size=scenario['batch_size'])
        human.update(batch)

        if human.get_trust_metric() < -threshold:
            if t < scenario['drift_start']:
                return {'outcome': 'fp', 'detection_step': t, 'cost': fp_penalty_cost}
            else:
                return {'outcome': 'detected', 'detection_step': t, 'cost': drift_severity * (t - scenario['drift_start'])}

    return {'outcome': 'missed', 'cost': drift_severity * (scenario['total_steps'] - scenario['drift_start']), 'detection_step': -1}

def find_optimal_threshold(target_scenario, thresholds, fp_cost):
    """Sweeps over thresholds to find optimal cost tradeoffs."""
    sweep_results = []

    for th in thresholds:
        costs = []
        outcomes = {'fp': 0, 'detected': 0, 'missed': 0}

        for _ in range(target_scenario['num_mc_runs']):
            res = run_simulation_with_fp(target_scenario, th, fp_cost)
            costs.append(res['cost'])
            outcomes[res['outcome']] += 1

        sweep_results.append({
            'threshold': th,
            'total_cost': np.mean(costs),
            'fp_rate': outcomes['fp'] / target_scenario['num_mc_runs'],
            'tp_rate': outcomes['detected'] / target_scenario['num_mc_runs'],
            'miss_rate': outcomes['missed'] / target_scenario['num_mc_runs']
        })

    return pd.DataFrame(sweep_results)
