# ==========================================
# main.py
# Orchestrates data generation, Monte Carlo
# loops, and saving of plots/data.
# ==========================================

import os
import zipfile
import pandas as pd
from config import (
    SINGLE_RUN_PARAMS, KL_VALUES, FP_PENALTY_COST,
    OPTIMIZATION_THRESHOLDS, TARGET_SCENARIO_INDICES,
    get_drift_scenarios
)
from simulations import (
    generate_dual_simulation_data,
    run_mc_experiment,
    find_optimal_threshold
)
from plotting import (
    plot_dual_simulation, plot_response_and_detection,
    plot_mean_cost, plot_optimization_tradeoff,
    plot_stacked_outcomes, plot_d_prime
)

def setup_directories():
    os.makedirs('figures', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    print("✓ Directories 'figures/' and 'results/' validated.")

def create_zip_archive(zip_filename="bayesian_model_project.zip"):
    """Packages all source code, figures, and results into a single zip file."""
    print(f"\n--- Creating Zip Archive: {zip_filename} ---")
    files_to_zip = [
        'config.py',
        'models.py',
        'simulations.py',
        'plotting.py',
        'main.py',
        'README.md'
    ]
    directories_to_zip = ['figures', 'results']

    with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Add standalone python scripts and readme
        for file in files_to_zip:
            if os.path.exists(file):
                zipf.write(file)
            else:
                print(f"  - Warning: {file} not found, skipping.")

        # Add generated directories and their contents
        for directory in directories_to_zip:
            if os.path.exists(directory):
                for root, dirs, files in os.walk(directory):
                    for file in files:
                        file_path = os.path.join(root, file)
                        zipf.write(file_path)

    print(f"✓ Successfully created {zip_filename} containing all scripts, figures, and results.")

def main():
    setup_directories()
    scenarios = get_drift_scenarios()

    print("\n--- Generating Figure 2: Dual Simulation ---")
    fig2_data = generate_dual_simulation_data(SINGLE_RUN_PARAMS)
    plot_dual_simulation(fig2_data, 'figures/fig2_dual_memory_dynamics.png')
    print("✓ Saved figures/fig2_dual_memory_dynamics.png")

    print("\n--- Running Monte Carlo for Figures 3 & 4 (This may take a minute) ---")
    mc_results_df = run_mc_experiment(scenarios, KL_VALUES)
    mc_results_df.to_csv('results/mc_drift_results.csv', index=False)

    plot_response_and_detection(mc_results_df, KL_VALUES, 'figures/fig3_response_time_detection.png')
    plot_mean_cost(mc_results_df, KL_VALUES, 'figures/fig4_mean_cost_delay.png')
    print("✓ Saved MC Results to 'results/mc_drift_results.csv'")
    print("✓ Saved figures/fig3_response_time_detection.png")
    print("✓ Saved figures/fig4_mean_cost_delay.png")

    print("\n--- Running Optimization Sweep for Figure 5 & Stacked Figure 6 ---")
    # Using 11th index (approx 70% drift) as default target like original notebook
    target_scenario = scenarios[11].copy()
    target_scenario['num_mc_runs'] = 1000

    opt_df = find_optimal_threshold(target_scenario, OPTIMIZATION_THRESHOLDS, FP_PENALTY_COST)
    opt_df.to_csv('results/optimization_sweep.csv', index=False)

    plot_optimization_tradeoff(opt_df, FP_PENALTY_COST, 'figures/fig5_optimization_tradeoff.png')
    plot_stacked_outcomes(opt_df, 'figures/fig6_outcome_proportions_stacked.png')
    print("✓ Saved Optimization Results to 'results/optimization_sweep.csv'")
    print("✓ Saved figures/fig5_optimization_tradeoff.png")
    print("✓ Saved figures/fig6_outcome_proportions_stacked.png")

    print("\n--- Running Multi-Scenario Optimization for Figure 7 (d') ---")
    combined_results = []
    for idx in TARGET_SCENARIO_INDICES:
        curr_scenario = scenarios[idx].copy()
        curr_scenario['num_mc_runs'] = 1000
        drift_magnitude = curr_scenario['human_prior_mean'] - curr_scenario['ai_drift_acc']

        df_res = find_optimal_threshold(curr_scenario, OPTIMIZATION_THRESHOLDS, FP_PENALTY_COST)
        df_res['scenario_index'] = idx
        df_res['drift_magnitude'] = drift_magnitude
        df_res['ai_drift_acc'] = curr_scenario['ai_drift_acc']
        combined_results.append(df_res)
        print(f"  -> Finished Scenario Index {idx}")

    final_combined_df = pd.concat(combined_results, ignore_index=True)
    final_combined_df.to_csv('results/d_prime_combined_results.csv', index=False)

    plot_d_prime(final_combined_df, FP_PENALTY_COST, 'figures/fig7_d_prime_sensitivity.png')
    print("✓ Saved D-Prime Data to 'results/d_prime_combined_results.csv'")
    print("✓ Saved figures/fig7_d_prime_sensitivity.png")

    # --- ZIP EVERYTHING TOGETHER ---
    create_zip_archive()

    print("\n🎉 Pipeline Execution and Archiving Complete!")

if __name__ == "__main__":
    main()
