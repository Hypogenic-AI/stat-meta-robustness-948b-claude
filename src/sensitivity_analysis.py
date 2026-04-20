"""
Sobol Sensitivity Analysis of Robustness Function
===================================================
Computes first-order and total Sobol indices to identify which
parameters most influence alignment robustness.
"""

import numpy as np
import json
import sys
from pathlib import Path
from SALib.sample import saltelli
from SALib.analyze import sobol
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from alignment_simulator import AlignmentSimulator, SimulatorConfig


def run_sobol_analysis(n_samples=4096):
    """
    Run Sobol sensitivity analysis on the robustness function.

    Uses Saltelli sampling to compute first-order (S1) and total (ST)
    Sobol indices, along with second-order interaction indices (S2).
    """
    param_names = [
        'interv_strength', 'data_comp', 'regularization', 'method_type',
        'model_scale', 'scu_density', 'rep_similarity', 'basin_width'
    ]

    # Define the problem for SALib
    problem = {
        'num_vars': 8,
        'names': param_names,
        'bounds': [
            [0.0, 1.0],   # intervention_strength
            [0.0, 1.0],   # data_composition
            [0.0, 1.0],   # regularization
            [0.0, 1.0],   # method_type
            [0.0, 1.0],   # model_scale
            [0.005, 0.03],  # scu_density
            [0.0, 1.0],   # rep_similarity
            [0.0, 1.0],   # basin_width
        ]
    }

    # Generate Saltelli samples
    print(f"Generating Saltelli samples (n={n_samples})...")
    X = saltelli.sample(problem, n_samples, calc_second_order=True)
    print(f"  Total evaluations: {X.shape[0]}")

    # Evaluate robustness function (no noise for sensitivity analysis)
    sim = AlignmentSimulator(SimulatorConfig(seed=42))
    Y = sim.robustness(X, noisy=False)

    # Run Sobol analysis
    print("Computing Sobol indices...")
    Si = sobol.analyze(problem, Y, calc_second_order=True,
                       conf_level=0.95, print_to_console=False)

    return Si, problem, param_names


def analyze_concentration(Si, param_names, alpha=0.70):
    """
    Test the sensitivity concentration hypothesis:
    Do the top-k parameters account for > alpha of total variance?
    """
    ST = Si['ST']
    sorted_idx = np.argsort(ST)[::-1]

    print("\n--- Sensitivity Concentration Analysis ---")
    print(f"Total Sobol indices (sorted):")
    cumulative = 0
    for rank, idx in enumerate(sorted_idx):
        cumulative += ST[idx]
        total_sum = ST.sum()
        frac = cumulative / total_sum
        print(f"  {rank+1}. {param_names[idx]:20s}: ST={ST[idx]:.4f} "
              f"(cumulative: {frac:.3f})")
        if frac >= alpha and rank == 0:
            k_alpha = rank + 1
        elif frac >= alpha:
            k_alpha = rank + 1

    # Find minimum k for alpha-concentration
    cumsum = np.cumsum(ST[sorted_idx])
    total = ST.sum()
    for k in range(1, len(ST) + 1):
        if cumsum[k-1] / total >= alpha:
            break

    print(f"\n  ({k}, {alpha})-sensitivity concentration: "
          f"Top {k} parameters account for {cumsum[k-1]/total:.3f} of total variance")

    return k, cumsum[k-1] / total


def analyze_interactions(Si, param_names):
    """Analyze second-order interaction effects."""
    S2 = Si['S2']
    n = len(param_names)

    print("\n--- Top Interaction Effects ---")
    interactions = []
    for i in range(n):
        for j in range(i+1, n):
            interactions.append((i, j, S2[i, j]))

    interactions.sort(key=lambda x: abs(x[2]), reverse=True)
    for i, j, val in interactions[:10]:
        print(f"  {param_names[i]:20s} × {param_names[j]:20s}: S2={val:.4f}")

    return interactions


def plot_sobol(Si, param_names):
    """Generate Sobol index plots."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 1. First-order and total indices bar chart
    ax = axes[0]
    x_pos = np.arange(len(param_names))
    width = 0.35
    ax.bar(x_pos - width/2, Si['S1'], width, label='First-order (S1)',
           yerr=Si['S1_conf'], capsize=3, color='steelblue', alpha=0.8)
    ax.bar(x_pos + width/2, Si['ST'], width, label='Total (ST)',
           yerr=Si['ST_conf'], capsize=3, color='coral', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(param_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Sobol Index')
    ax.set_title('First-Order and Total Sobol Indices')
    ax.legend(fontsize=8)
    ax.axhline(0, color='k', lw=0.5)

    # 2. Interaction heatmap
    ax = axes[1]
    S2 = Si['S2']
    im = ax.imshow(np.abs(S2), cmap='YlOrRd', aspect='auto')
    ax.set_xticks(x_pos)
    ax.set_yticks(x_pos)
    ax.set_xticklabels(param_names, rotation=45, ha='right', fontsize=7)
    ax.set_yticklabels(param_names, fontsize=7)
    ax.set_title('Second-Order Interaction |S2|')
    plt.colorbar(im, ax=ax, shrink=0.8)

    # 3. Cumulative variance explained
    ax = axes[2]
    ST = Si['ST']
    sorted_idx = np.argsort(ST)[::-1]
    cumsum = np.cumsum(ST[sorted_idx]) / ST.sum()
    sorted_names = [param_names[i] for i in sorted_idx]
    ax.bar(range(len(ST)), ST[sorted_idx] / ST.sum(), color='steelblue', alpha=0.7)
    ax.plot(range(len(ST)), cumsum, 'ro-', markersize=5, label='Cumulative')
    ax.axhline(0.70, color='gray', linestyle='--', alpha=0.5, label='70% threshold')
    ax.axhline(0.90, color='gray', linestyle=':', alpha=0.5, label='90% threshold')
    ax.set_xticks(range(len(ST)))
    ax.set_xticklabels(sorted_names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Fraction of Total Variance')
    ax.set_title('Cumulative Variance Explained')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('figures/sobol_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved figures/sobol_analysis.png")


def main():
    print("=" * 60)
    print("Sobol Sensitivity Analysis")
    print("=" * 60)

    Si, problem, param_names = run_sobol_analysis(n_samples=4096)

    # Print first-order indices
    print("\n--- First-Order Sobol Indices ---")
    for i, name in enumerate(param_names):
        print(f"  {name:20s}: S1={Si['S1'][i]:.4f} ± {Si['S1_conf'][i]:.4f}")

    # Print total indices
    print("\n--- Total Sobol Indices ---")
    for i, name in enumerate(param_names):
        print(f"  {name:20s}: ST={Si['ST'][i]:.4f} ± {Si['ST_conf'][i]:.4f}")

    # Concentration analysis
    k, frac = analyze_concentration(Si, param_names)

    # Interaction analysis
    interactions = analyze_interactions(Si, param_names)

    # Plot
    plot_sobol(Si, param_names)

    # Save results
    results = {
        'S1': {name: float(Si['S1'][i]) for i, name in enumerate(param_names)},
        'S1_conf': {name: float(Si['S1_conf'][i]) for i, name in enumerate(param_names)},
        'ST': {name: float(Si['ST'][i]) for i, name in enumerate(param_names)},
        'ST_conf': {name: float(Si['ST_conf'][i]) for i, name in enumerate(param_names)},
        'concentration_k': k,
        'concentration_frac': float(frac),
        'top_interactions': [
            {'param1': param_names[i], 'param2': param_names[j], 'S2': float(v)}
            for i, j, v in interactions[:5]
        ]
    }
    with open('results/sobol_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to results/sobol_results.json")

    return Si, param_names


if __name__ == '__main__':
    Si, param_names = main()
