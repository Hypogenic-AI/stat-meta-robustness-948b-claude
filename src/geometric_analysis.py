"""
Geometric Characterization of Robustness Gaps
================================================
Analyzes the geometric properties of robustness gap regions,
including connectivity, volume, invariance zones, and feature saturation.
"""

import numpy as np
import json
import sys
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).parent))
from alignment_simulator import AlignmentSimulator, SimulatorConfig


def compute_gap_volume(sim, n_samples=50000, epsilon=0.3, seed=42):
    """
    Estimate the volume fraction of robustness gaps via Monte Carlo.

    Gap(ε) = μ({x ∈ X : R(x) < ε})

    Returns volume fractions for multiple thresholds.
    """
    rng = np.random.RandomState(seed)
    X = np.column_stack([
        rng.uniform(0, 1, (n_samples, 4)),  # intervention params
        rng.uniform(0.005, 0.03, n_samples),  # scu_density
        rng.uniform(0, 1, (n_samples, 3))   # other model props
    ])
    # Reorder: the simulator expects [p1,p2,p3,p4, m1,m2,m3,m4]
    # m1=model_scale, m2=scu_density, m3=rep_similarity, m4=basin_width
    X_eval = np.column_stack([
        X[:, 0], X[:, 1], X[:, 2], X[:, 3],  # p
        X[:, 5], X[:, 4], X[:, 6], X[:, 7]   # m (scale, scu, rep_sim, basin)
    ])

    R = sim.robustness(X_eval, noisy=False)

    thresholds = np.arange(0.05, 1.0, 0.05)
    volumes = {}
    for eps in thresholds:
        vol = np.mean(R < eps)
        volumes[f'{eps:.2f}'] = float(vol)

    return volumes, R, X_eval


def analyze_connectivity(sim, epsilon=0.3, n_samples=5000, neighbor_radius=0.15):
    """
    Analyze connectivity of the robustness gap region G_ε.

    Construct a neighborhood graph on points in G_ε and count
    connected components. If the gap is geometrically regular,
    it should have few large components (not many scattered points).
    """
    rng = np.random.RandomState(42)
    X = np.column_stack([
        rng.uniform(0, 1, (n_samples, 4)),
        rng.uniform(0.005, 0.03, n_samples),
        rng.uniform(0, 1, (n_samples, 3))
    ])
    X_eval = np.column_stack([
        X[:, 0], X[:, 1], X[:, 2], X[:, 3],
        X[:, 5], X[:, 4], X[:, 6], X[:, 7]
    ])

    R = sim.robustness(X_eval, noisy=False)
    gap_mask = R < epsilon
    X_gap = X_eval[gap_mask]

    if len(X_gap) < 2:
        return {'n_components': 0, 'n_gap_points': len(X_gap)}

    # Build neighborhood graph (sparse for memory efficiency)
    # Use random subsampling if too many points
    max_points = 2000
    if len(X_gap) > max_points:
        idx = rng.choice(len(X_gap), max_points, replace=False)
        X_gap_sub = X_gap[idx]
    else:
        X_gap_sub = X_gap

    D = squareform(pdist(X_gap_sub, metric='euclidean'))
    adj = (D < neighbor_radius).astype(int)
    np.fill_diagonal(adj, 0)

    n_comp, labels = connected_components(csr_matrix(adj), directed=False)

    # Compute component sizes
    comp_sizes = np.bincount(labels)
    largest = comp_sizes.max()

    return {
        'n_gap_points': int(gap_mask.sum()),
        'n_total_points': n_samples,
        'gap_fraction': float(gap_mask.mean()),
        'n_components': int(n_comp),
        'largest_component_fraction': float(largest / len(X_gap_sub)),
        'component_sizes': sorted(comp_sizes.tolist(), reverse=True)[:10],
        'neighbor_radius': neighbor_radius
    }


def analyze_invariance_zones(sim, n_grid=30, delta=0.02):
    """
    Identify invariance zones: regions where ‖∇R(x)‖ < δ.

    Uses finite differences to approximate the gradient of R.
    Focus on 2D slices for visualization.
    """
    # Create 2D grid over (intervention_strength, scu_density)
    # Fix other parameters at their midpoints
    strengths = np.linspace(0.01, 0.99, n_grid)
    scu_densities = np.linspace(0.006, 0.029, n_grid)

    S, D = np.meshgrid(strengths, scu_densities)
    n_points = S.size

    # Fixed midpoint values for other parameters
    base_x = np.zeros((n_points, 8))
    base_x[:, 0] = S.ravel()   # intervention_strength
    base_x[:, 1] = 0.5         # data_composition
    base_x[:, 2] = 0.3         # regularization
    base_x[:, 3] = 0.5         # method_type
    base_x[:, 4] = 0.5         # model_scale
    base_x[:, 5] = D.ravel()   # scu_density
    base_x[:, 6] = 0.5         # rep_similarity
    base_x[:, 7] = 0.5         # basin_width

    R = sim.robustness(base_x, noisy=False)

    # Compute gradient via finite differences
    h = 1e-4
    grad_norm = np.zeros(n_points)
    for dim in range(8):
        x_plus = base_x.copy()
        x_minus = base_x.copy()
        x_plus[:, dim] += h
        x_minus[:, dim] -= h
        # Clip to bounds
        if dim == 5:  # scu_density
            x_plus[:, dim] = np.clip(x_plus[:, dim], 0.005, 0.03)
            x_minus[:, dim] = np.clip(x_minus[:, dim], 0.005, 0.03)
        else:
            x_plus[:, dim] = np.clip(x_plus[:, dim], 0, 1)
            x_minus[:, dim] = np.clip(x_minus[:, dim], 0, 1)

        dR = (sim.robustness(x_plus, noisy=False) - sim.robustness(x_minus, noisy=False))
        dR /= (x_plus[:, dim] - x_minus[:, dim] + 1e-10)
        grad_norm += dR ** 2

    grad_norm = np.sqrt(grad_norm).reshape(n_grid, n_grid)
    R_grid = R.reshape(n_grid, n_grid)

    # Identify invariance zones
    invariance_mask = grad_norm < delta
    invariance_fraction = invariance_mask.mean()

    # Partial derivatives for feature saturation analysis
    # ∂R/∂(intervention_strength) at each grid point
    x_plus = base_x.copy()
    x_minus = base_x.copy()
    x_plus[:, 0] += h
    x_minus[:, 0] -= h
    x_plus[:, 0] = np.clip(x_plus[:, 0], 0, 1)
    x_minus[:, 0] = np.clip(x_minus[:, 0], 0, 1)
    dR_strength = (sim.robustness(x_plus, noisy=False) - sim.robustness(x_minus, noisy=False))
    dR_strength /= (x_plus[:, 0] - x_minus[:, 0] + 1e-10)
    saturation_mask = np.abs(dR_strength.reshape(n_grid, n_grid)) < delta

    return {
        'R_grid': R_grid,
        'grad_norm': grad_norm,
        'invariance_fraction': float(invariance_fraction),
        'saturation_fraction': float(saturation_mask.mean()),
        'strengths': strengths,
        'scu_densities': scu_densities,
        'invariance_mask': invariance_mask,
        'saturation_mask': saturation_mask
    }


def analyze_dose_response(sim, n_points=100):
    """
    Analyze dose-response: how R changes as intervention strength increases,
    for different model property configurations.
    """
    strengths = np.linspace(0.01, 0.99, n_points)
    configs = {
        'low_scu_low_basin': {'scu': 0.008, 'basin': 0.2, 'rep_sim': 0.5},
        'high_scu_high_basin': {'scu': 0.025, 'basin': 0.8, 'rep_sim': 0.3},
        'high_scu_low_basin': {'scu': 0.025, 'basin': 0.2, 'rep_sim': 0.5},
        'high_rep_sim': {'scu': 0.015, 'basin': 0.5, 'rep_sim': 0.9},
        'low_rep_sim': {'scu': 0.015, 'basin': 0.5, 'rep_sim': 0.1},
    }

    curves = {}
    for name, cfg in configs.items():
        X = np.zeros((n_points, 8))
        X[:, 0] = strengths
        X[:, 1] = 0.5   # data_comp
        X[:, 2] = 0.3   # reg
        X[:, 3] = 0.5   # method
        X[:, 4] = 0.5   # scale
        X[:, 5] = cfg['scu']
        X[:, 6] = cfg['rep_sim']
        X[:, 7] = cfg['basin']
        R = sim.robustness(X, noisy=False)
        curves[name] = R

    return strengths, curves


def plot_geometric_analysis(vol_data, R_all, connectivity, inv_data, dose_data):
    """Generate geometric analysis plots."""
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)

    # 1. Gap volume CDF
    ax = fig.add_subplot(gs[0, 0])
    thresholds = sorted([float(k) for k in vol_data.keys()])
    volumes = [vol_data[f'{t:.2f}'] for t in thresholds]
    ax.plot(thresholds, volumes, 'b-o', markersize=4)
    ax.axvline(0.3, color='r', linestyle='--', alpha=0.5, label='ε=0.3')
    ax.set_xlabel('Threshold ε')
    ax.set_ylabel('Gap Volume Gap(ε)')
    ax.set_title('Robustness Gap Volume Fraction')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Distribution of R
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(R_all, bins=50, density=True, color='steelblue', alpha=0.7, edgecolor='white')
    ax.axvline(0.3, color='r', linestyle='--', lw=2, label='Gap threshold')
    ax.set_xlabel('Robustness R(x)')
    ax.set_ylabel('Density')
    ax.set_title('Distribution of Robustness Scores')
    ax.legend()

    # 3. Robustness heatmap (strength vs scu_density)
    ax = fig.add_subplot(gs[0, 2])
    im = ax.contourf(inv_data['strengths'], inv_data['scu_densities'],
                      inv_data['R_grid'], levels=20, cmap='RdYlGn')
    ax.contour(inv_data['strengths'], inv_data['scu_densities'],
               inv_data['R_grid'], levels=[0.3], colors='red', linewidths=2)
    ax.set_xlabel('Intervention Strength')
    ax.set_ylabel('SCU Density')
    ax.set_title('Robustness Landscape R(strength, scu)')
    plt.colorbar(im, ax=ax, label='R(x)')

    # 4. Gradient norm heatmap
    ax = fig.add_subplot(gs[1, 0])
    im = ax.contourf(inv_data['strengths'], inv_data['scu_densities'],
                      inv_data['grad_norm'], levels=20, cmap='hot_r')
    ax.contour(inv_data['strengths'], inv_data['scu_densities'],
               inv_data['invariance_mask'].astype(float),
               levels=[0.5], colors='cyan', linewidths=2, linestyles='--')
    ax.set_xlabel('Intervention Strength')
    ax.set_ylabel('SCU Density')
    ax.set_title('Gradient Norm ‖∇R‖ (cyan = invariance zone)')
    plt.colorbar(im, ax=ax, label='‖∇R‖')

    # 5. Feature saturation map
    ax = fig.add_subplot(gs[1, 1])
    im = ax.contourf(inv_data['strengths'], inv_data['scu_densities'],
                      inv_data['saturation_mask'].astype(float),
                      levels=[-0.5, 0.5, 1.5], colors=['lightgray', 'orange'], alpha=0.7)
    ax.set_xlabel('Intervention Strength')
    ax.set_ylabel('SCU Density')
    ax.set_title('Feature Saturation (∂R/∂strength ≈ 0)')

    # 6. Dose-response curves
    ax = fig.add_subplot(gs[1, 2])
    strengths, curves = dose_data
    colors = plt.cm.Set1(np.linspace(0, 1, len(curves)))
    for (name, R_curve), c in zip(curves.items(), colors):
        label = name.replace('_', ' ')
        ax.plot(strengths, R_curve, color=c, label=label, lw=1.5)
    ax.set_xlabel('Intervention Strength')
    ax.set_ylabel('Robustness R')
    ax.set_title('Dose-Response Curves')
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(True, alpha=0.3)

    # 7. Connectivity summary (text)
    ax = fig.add_subplot(gs[2, 0])
    ax.axis('off')
    text = (
        f"Connectivity Analysis (ε = 0.3)\n"
        f"{'─' * 35}\n"
        f"Total points sampled: {connectivity['n_total_points']}\n"
        f"Points in gap: {connectivity['n_gap_points']}\n"
        f"Gap fraction: {connectivity['gap_fraction']:.3f}\n"
        f"Connected components: {connectivity['n_components']}\n"
        f"Largest component: {connectivity['largest_component_fraction']:.3f}\n"
        f"Top component sizes: {connectivity['component_sizes'][:5]}"
    )
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # 8. Invariance zone summary
    ax = fig.add_subplot(gs[2, 1])
    ax.axis('off')
    text = (
        f"Invariance Zone Analysis\n"
        f"{'─' * 35}\n"
        f"Gradient threshold δ: 0.02\n"
        f"Invariance zone fraction: {inv_data['invariance_fraction']:.3f}\n"
        f"Feature saturation fraction: {inv_data['saturation_fraction']:.3f}\n"
        f"\nInterpretation:\n"
        f"Invariance zones = regions where\n"
        f"robustness is flat w.r.t. ALL params\n"
        f"Saturation = flat w.r.t. intervention\n"
        f"strength only (model resists further\n"
        f"alignment)"
    )
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # 9. Gap volume vs threshold
    ax = fig.add_subplot(gs[2, 2])
    # Derivative of volume (density of robustness distribution at threshold)
    dV = np.gradient(volumes, thresholds)
    ax.plot(thresholds, dV, 'b-', lw=2)
    ax.fill_between(thresholds, dV, alpha=0.2, color='blue')
    ax.set_xlabel('Threshold ε')
    ax.set_ylabel('dGap(ε)/dε')
    ax.set_title('Gap Volume Density (Robustness PDF)')
    ax.grid(True, alpha=0.3)

    plt.savefig('figures/geometric_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved figures/geometric_analysis.png")


def main():
    print("=" * 60)
    print("Geometric Characterization of Robustness Gaps")
    print("=" * 60)

    sim = AlignmentSimulator(SimulatorConfig(seed=42))

    # 1. Gap volume estimation
    print("\n--- Gap Volume Estimation ---")
    vol_data, R_all, X_all = compute_gap_volume(sim, n_samples=50000)
    for eps in ['0.20', '0.30', '0.40', '0.50']:
        print(f"  Gap({eps}): {vol_data[eps]:.4f}")

    # 2. Connectivity analysis
    print("\n--- Connectivity Analysis ---")
    connectivity = analyze_connectivity(sim, epsilon=0.3, n_samples=5000)
    print(f"  Gap points: {connectivity['n_gap_points']}/{connectivity['n_total_points']}")
    print(f"  Connected components: {connectivity['n_components']}")
    print(f"  Largest component fraction: {connectivity['largest_component_fraction']:.3f}")

    # 3. Invariance zone analysis
    print("\n--- Invariance Zone Analysis ---")
    inv_data = analyze_invariance_zones(sim, n_grid=50, delta=0.02)
    print(f"  Invariance zone fraction (‖∇R‖ < 0.02): {inv_data['invariance_fraction']:.3f}")
    print(f"  Saturation fraction (|∂R/∂strength| < 0.02): {inv_data['saturation_fraction']:.3f}")

    # 4. Dose-response analysis
    print("\n--- Dose-Response Analysis ---")
    dose_data = analyze_dose_response(sim)

    # Plot
    plot_geometric_analysis(vol_data, R_all, connectivity, inv_data, dose_data)

    # Save results
    results = {
        'gap_volumes': vol_data,
        'connectivity': {k: v for k, v in connectivity.items()
                        if k != 'component_sizes' or True},
        'invariance_fraction': float(inv_data['invariance_fraction']),
        'saturation_fraction': float(inv_data['saturation_fraction']),
    }
    with open('results/geometric_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print("\nResults saved to results/geometric_results.json")

    return results


if __name__ == '__main__':
    results = main()
