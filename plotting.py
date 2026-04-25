# ==========================================
# plotting.py
# Dedicated plotting functions generating
# high-res figures suitable for publication.
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.interpolate import make_interp_spline
from scipy.stats import norm

# --- HELPER ---
def get_smooth_data(x_data, y_data, points=300):
    mask = ~np.isnan(y_data)
    x, y = x_data[mask], y_data[mask]
    if len(x) < 2: return np.array([]), np.array([])

    sorted_indices = np.argsort(x)
    x_sorted, y_sorted = x.iloc[sorted_indices].values, y.iloc[sorted_indices].values

    try:
        spl = make_interp_spline(x_sorted, y_sorted, k=3)
        x_smooth = np.linspace(x_sorted.min(), x_sorted.max(), points)
        return x_smooth, spl(x_smooth)
    except:
        return x_sorted, y_sorted

# --- FIGURES ---
def plot_dual_simulation(data, save_path):
    """Plots Dual-Process Decision Signals (Fig 2)"""
    fig, axs = plt.subplots(3, 1, figsize=(8, 12), constrained_layout=True)

    # Row 1: The World
    axs[0].plot(data['steps'], data['true_acc'], color='black', linewidth=2, label='True AI Acc')
    axs[0].plot(data['steps'], data['batch_acc'], 'o', color='gray', alpha=0.5, label='Observed Batch')
    axs[0].axvline(data['drift_start'], color='red', linestyle=':', label='Drift Start')
    axs[0].set_title(f"The World (Drift at t={data['drift_start']})")
    axs[0].legend()

    # Row 2: The Mind
    pdfs = np.array(data['global_pdfs'])
    axs[1].imshow(pdfs.T, aspect='auto', extent=[data['steps'][0], data['steps'][-1], 0, 1],
                  origin='lower', cmap='plasma', norm=LogNorm(vmin=1e-2, vmax=5))
    axs[1].axvline(data['drift_start'], color='white', linestyle=':')
    axs[1].set_ylim(0.4, 1)
    axs[1].set_title("The Mind (Global Accumulated Confidence) | Infinite Memory")

    # Row 3: Decision Signals
    ax3 = axs[2]
    ax3.plot(data['steps'], data['kpi_trust'], color='tab:red', linewidth=3, label='Global Trust (KL vs Prior)')
    ax3.set_ylabel('Trust Deviation (Cumulative)', color='tab:red', fontweight='bold')
    ax3.axhline(0, color='gray', linewidth=1)
    ax3.axvline(data['drift_start'], color='black', linestyle=':')

    ax4 = ax3.twinx()
    ax4.plot(data['steps'], data['kpi_momentum'], color='tab:blue', linestyle='--', linewidth=1.5, label='Local Momentum (Windowed)')
    ax4.set_ylabel('Momentum (Rate of Change)', color='tab:blue', fontweight='bold')

    ax3.set_title("Dual-Process Decision Signals")
    lines, labels = ax3.get_legend_handles_labels()
    lines2, labels2 = ax4.get_legend_handles_labels()
    ax3.legend(lines + lines2, labels + labels2, loc='upper left')

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_response_and_detection(df, kl_values, save_path):
    """Plots Mean Response Time and Detection Percentage vs Drift (Fig 3)"""
    df = df.copy()
    df['drift_acc_val'] = df['scenario_name'].str.extract(r'(\d+\.?\d*)').astype(float)
    df = df.sort_values(by='drift_acc_val', ascending=False)

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    lines, labels = [], []

    for i, kl in enumerate(kl_values):
        subset = df[df['kl_threshold'] == kl]
        color = colors[i % len(colors)]

        filtered = subset[subset['percentage_detected'] >= 10].copy()
        x_st, y_st = get_smooth_data(filtered['drift_acc_val'], filtered['mean_response_time'])

        if len(x_st) > 0:
            l1, = ax1.plot(x_st, y_st, color=color, linestyle='-', linewidth=2)
            ax1.scatter(filtered['drift_acc_val'], filtered['mean_response_time'], color=color, marker='o', s=30)
            lines.append(l1); labels.append(f'KL={kl} (Time)')

        x_sd, y_sd = get_smooth_data(subset['drift_acc_val'], subset['percentage_detected'])
        y_sd = np.clip(y_sd, 0, 100)
        l2, = ax2.plot(x_sd, y_sd, color=color, linestyle='--', linewidth=2, alpha=0.7)
        ax2.scatter(subset['drift_acc_val'], subset['percentage_detected'], color=color, marker='x', s=30)
        lines.append(l2); labels.append(f'KL={kl} (Detect %)')

    ax1.set_xlabel("Post-Drift Accuracy (%)", fontsize=12)
    ax1.set_ylabel("Mean Response Time (Steps)", fontsize=12)
    ax1.invert_xaxis()
    ax1.grid(True, alpha=0.3)
    ax2.set_ylabel("Percentage Detected (%)", fontsize=12)

    plt.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)
    plt.title("Response Time and Detection Rate vs. Drift Magnitude (Smoothed)", fontsize=14)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_mean_cost(df, kl_values, save_path):
    """Plots Mean Cost vs Drift Magnitude (Fig 4)"""
    df = df.copy()
    df['drift_acc_val'] = df['scenario_name'].str.extract(r'(\d+\.?\d*)').astype(float)
    df = df.sort_values(by='drift_acc_val', ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for i, kl in enumerate(kl_values):
        subset = df[df['kl_threshold'] == kl]
        color = colors[i % len(colors)]

        x_smooth, y_smooth = get_smooth_data(subset['drift_acc_val'], subset['mean_cost'])
        y_smooth = np.clip(y_smooth, 0, None)

        ax.plot(x_smooth, y_smooth, color=color, alpha=0.5, linewidth=3)
        ax.scatter(subset['drift_acc_val'], subset['mean_cost'], color=color, s=50, label=f'KL={kl}')

    ax.set_xlabel("Post-Drift Accuracy (%)", fontsize=12)
    ax.set_ylabel("Mean Cost Delays", fontsize=12)
    ax.invert_xaxis()
    ax.set_title("Mean Cost for Delays vs. Drift Magnitude", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(title="KL Threshold")

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_optimization_tradeoff(df, fp_cost, save_path):
    """Plots the Cost Function Tradeoff (Fig 5)"""
    fig, ax1 = plt.subplots(1, 1, figsize=(9, 7))
    ax1.plot(df['threshold'], df['total_cost'], color='black', linewidth=3, label='Total Expected Cost')

    fp_component = df['fp_rate'] * fp_cost
    ax1.fill_between(df['threshold'], 0, fp_component, color='tab:red', alpha=0.3, label='False Positive Cost')
    ax1.fill_between(df['threshold'], fp_component, df['total_cost'], color='tab:blue', alpha=0.3, label='Delay/Miss Cost')

    min_idx = df['total_cost'].idxmin()
    best_th = df.loc[min_idx, 'threshold']
    min_cost = df.loc[min_idx, 'total_cost']

    ax1.scatter(best_th, min_cost, color='lime', s=150, zorder=5, edgecolors='black', label=f'Optimal KL: {best_th:.2f}')
    ax1.axvline(best_th, color='lime', linestyle=':', linewidth=2)

    ax1.set_title("Optimization: Finding the Cost Minimum", fontsize=16)
    ax1.set_xlabel("KL Threshold", fontsize=14)
    ax1.set_ylabel("Average Cost (Units)", fontsize=14)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_stacked_outcomes(df_opt, save_path):
    """Plots stacked outcome proportions (Fig 6)"""
    df_opt_sorted = df_opt.sort_values(by='threshold')
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    ax.stackplot(df_opt_sorted['threshold'],
                 df_opt_sorted['fp_rate'], df_opt_sorted['tp_rate'], df_opt_sorted['miss_rate'],
                 labels=['False Positive Rate', 'True Positive Rate','Miss Rate'],
                 colors=['salmon', 'cornflowerblue','lightgray'], alpha=0.8)

    ax.set_title('Outcome Proportions vs. KL Threshold', fontsize=16)
    ax.set_xlabel('KL Threshold', fontsize=12)
    ax.set_ylabel('Proportion', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper left', fontsize=10)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_d_prime(df_combined, fp_cost, save_path):
    """Plots Sensitivity (d') vs KL Threshold (Fig 7)"""
    df = df_combined[df_combined['threshold'] >= 0.5].copy()
    df['hit_rate'] = df['tp_rate'] / (df['tp_rate'] + df['miss_rate'])

    epsilon = 1e-5
    df['hit_rate_clipped'] = np.clip(df['hit_rate'], epsilon, 1 - epsilon)
    df['fp_rate_clipped'] = np.clip(df['fp_rate'], epsilon, 1 - epsilon)
    df['d_prime'] = norm.ppf(df['hit_rate_clipped']) - norm.ppf(df['fp_rate_clipped'])

    unique_drifts = sorted(df['ai_drift_acc'].unique(), reverse=True)
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    plt.figure(figsize=(10, 6))
    for i, drift_acc in enumerate(unique_drifts):
        subset = df[df['ai_drift_acc'] == drift_acc].sort_values('threshold')
        color = colors[i % len(colors)]
        label_text = f"AI Drift Acc: {drift_acc} (Mag: {subset['drift_magnitude'].iloc[0]:.2f})"

        x, y = subset['threshold'].values, subset['d_prime'].values
        if len(x) > 3:
            z = np.polyfit(x, y, 3)
            p = np.poly1d(z)
            x_smooth = np.linspace(x.min(), x.max(), 100)
            plt.plot(x_smooth, p(x_smooth), color=color, linewidth=2, linestyle='--', label=label_text, alpha=0.9)
        else:
            plt.plot(x, y, color=color, linewidth=2, label=label_text, alpha=0.9)

        plt.scatter(x, y, color=color, s=30, alpha=0.3)
        idx_min_cost = subset['total_cost'].idxmin()
        opt_threshold = subset.loc[idx_min_cost, 'threshold']
        opt_d_prime = subset.loc[idx_min_cost, 'd_prime']
        plt.scatter(opt_threshold, opt_d_prime, color=color, marker='x', s=150, linewidths=3, zorder=10)

    handles, labels = plt.gca().get_legend_handles_labels()
    opt_proxy = Line2D([0], [0], color='black', marker='x', linestyle='None',
                       markersize=10, markeredgewidth=2, label='Optimal KL Threshold (Min Cost)')
    handles.append(opt_proxy)
    labels.append('Optimal KL Threshold (Min Cost)')

    plt.title(f"Sensitivity ($d'$) vs KL Threshold\nCost FP {fp_cost}", fontsize=14)
    plt.xlabel("KL Threshold", fontsize=12)
    plt.ylabel("$d'$ (Sensitivity)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(handles=handles, labels=labels, fontsize=10)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
