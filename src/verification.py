"""
Computational Verification of Theoretical Results
===================================================
Verifies the mathematical theorems established in this research
through computational experiments.
"""

import numpy as np
import json
import sys
from pathlib import Path
from scipy import stats
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from alignment_simulator import AlignmentSimulator, SimulatorConfig


def verify_theorem1_regularity(n_slices=20, n_grid=100):
    """
    Verify Theorem 1 (Regularity of Robustness Gaps):
    The sublevel set G_ε = {x : R(x) < ε} has non-empty interior and is
    path-connected in appropriate 2D projections.

    We verify this by:
    1. Showing R is continuous (Lipschitz) via finite-difference estimates
    2. Showing the ε-sublevel set is non-empty for a range of ε
    3. Demonstrating path-connectivity in 2D slices via contour analysis
    """
    print("=" * 60)
    print("Verifying Theorem 1: Regularity of Robustness Gaps")
    print("=" * 60)

    sim = AlignmentSimulator(SimulatorConfig(seed=42))
    results = {}

    # 1. Lipschitz continuity verification
    print("\n--- Lipschitz Continuity Check ---")
    rng = np.random.RandomState(42)
    n_pairs = 10000
    X1 = np.column_stack([
        rng.uniform(0, 1, (n_pairs, 4)),
        rng.uniform(0.005, 0.03, n_pairs),
        rng.uniform(0, 1, (n_pairs, 3))
    ])
    # Small perturbations
    delta = rng.normal(0, 0.01, X1.shape)
    X2 = np.clip(X1 + delta, 0, 1)
    X2[:, 4] = np.clip(X2[:, 4], 0.005, 0.03)

    R1 = sim.robustness(X1, noisy=False)
    R2 = sim.robustness(X2, noisy=False)

    dR = np.abs(R1 - R2)
    dX = np.linalg.norm(X1 - X2, axis=1)
    ratios = dR / (dX + 1e-10)

    lipschitz_est = np.percentile(ratios, 99)
    print(f"  Estimated Lipschitz constant (99th percentile): {lipschitz_est:.4f}")
    print(f"  Max |R(x)-R(y)|/|x-y|: {ratios.max():.4f}")
    print(f"  Mean ratio: {ratios.mean():.4f}")
    results['lipschitz_99pct'] = float(lipschitz_est)
    results['lipschitz_max'] = float(ratios.max())

    # 2. Non-emptiness of sublevel sets
    print("\n--- Non-emptiness of Sublevel Sets ---")
    n_test = 50000
    X_test = np.column_stack([
        rng.uniform(0, 1, (n_test, 4)),
        rng.uniform(0.005, 0.03, n_test),
        rng.uniform(0, 1, (n_test, 3))
    ])
    R_test = sim.robustness(X_test, noisy=False)

    for eps in [0.1, 0.2, 0.3, 0.4, 0.5]:
        frac = np.mean(R_test < eps)
        print(f"  G_{eps:.1f} non-empty: {frac > 0} (volume fraction: {frac:.4f})")
    results['sublevel_volumes'] = {f'{eps:.1f}': float(np.mean(R_test < eps))
                                    for eps in np.arange(0.1, 0.6, 0.1)}

    # 3. Path-connectivity in 2D slices
    print("\n--- Path-Connectivity in 2D Projections ---")
    eps = 0.3
    connected_count = 0
    total_slices = 0

    for dim_pair in [(0, 5), (0, 6), (0, 7), (5, 6), (5, 7), (6, 7)]:
        d1, d2 = dim_pair
        grid_1d = np.linspace(0.01, 0.99, n_grid)
        if d1 == 5 or d2 == 5:
            grid_scu = np.linspace(0.006, 0.029, n_grid)

        G1, G2 = np.meshgrid(
            grid_scu if d1 == 5 else grid_1d,
            grid_scu if d2 == 5 else grid_1d
        )

        X_grid = np.full((n_grid * n_grid, 8), 0.5)
        X_grid[:, 5] = 0.015  # default scu
        X_grid[:, d1] = G1.ravel()
        X_grid[:, d2] = G2.ravel()

        R_grid = sim.robustness(X_grid, noisy=False)
        gap_mask = (R_grid < eps).reshape(n_grid, n_grid)

        # Check if gap region is connected using flood-fill
        from scipy.ndimage import label
        labeled, n_features = label(gap_mask)
        total_slices += 1
        if n_features > 0:
            sizes = [np.sum(labeled == i) for i in range(1, n_features + 1)]
            largest_frac = max(sizes) / gap_mask.sum() if gap_mask.sum() > 0 else 0
            print(f"  Dims ({d1},{d2}): {n_features} components, "
                  f"largest={largest_frac:.3f}, gap pixels={gap_mask.sum()}")
            if largest_frac > 0.8:
                connected_count += 1
        else:
            print(f"  Dims ({d1},{d2}): empty gap region")

    results['connected_slices'] = connected_count
    results['total_slices'] = total_slices
    print(f"\n  Path-connected in {connected_count}/{total_slices} 2D slices "
          f"(largest component > 80% of gap)")

    return results


def verify_theorem2_gp_convergence(n_trials=10):
    """
    Verify Theorem 2 (GP Metamodel Convergence):
    RMSE(n) = O(n^{-α/d}) for some α > 0 determined by kernel smoothness.

    We verify the convergence rate by fitting the RMSE as a function of n.
    """
    print("\n" + "=" * 60)
    print("Verifying Theorem 2: GP Convergence Rate")
    print("=" * 60)

    sim = AlignmentSimulator(SimulatorConfig(seed=42))

    # Fixed large test set
    sim.rng = np.random.RandomState(999)
    X_test = sim.sample_parameters(500, method='lhs')
    y_test = sim.robustness(X_test, noisy=False)

    n_values = [30, 50, 75, 100, 150, 200, 300, 400, 500]
    rmses = []
    r2s = []

    for trial in range(n_trials):
        trial_rmses = []
        for n in n_values:
            sim.rng = np.random.RandomState(42 + trial)
            X_train = sim.sample_parameters(n, method='lhs')
            y_train = sim.robustness(X_train, noisy=True)

            kernel = (ConstantKernel(1.0) *
                     Matern(length_scale=np.ones(8), nu=2.5) +
                     WhiteKernel(noise_level=1e-3))
            gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                          random_state=42)
            gp.fit(X_train, y_train)
            y_pred = gp.predict(X_test)
            trial_rmses.append(np.sqrt(mean_squared_error(y_test, y_pred)))

        rmses.append(trial_rmses)

    rmses = np.array(rmses)  # (n_trials, len(n_values))
    mean_rmse = rmses.mean(axis=0)
    std_rmse = rmses.std(axis=0)

    # Fit power law: RMSE = C * n^(-alpha)
    log_n = np.log(n_values)
    log_rmse = np.log(mean_rmse)
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_n, log_rmse)

    alpha = -slope
    C = np.exp(intercept)

    print(f"\n--- Convergence Rate ---")
    print(f"  Fitted: RMSE = {C:.4f} × n^(-{alpha:.4f})")
    print(f"  R² of power law fit: {r_value**2:.4f}")
    print(f"  p-value: {p_value:.2e}")
    print(f"\n  n-dependent RMSE:")
    for i, n in enumerate(n_values):
        print(f"    n={n:4d}: RMSE={mean_rmse[i]:.4f} ± {std_rmse[i]:.4f}")

    # Theoretical rate for Matern 2.5 in d=8: α/d where α = ν + d/2 = 2.5 + 4 = 6.5
    # So rate should be ~6.5/8 ≈ 0.81 (but this is for the RKHS, empirical may differ)
    print(f"\n  Empirical rate α = {alpha:.4f}")
    print(f"  Theoretical Matern rate bound: ν/d = {2.5/8:.4f} (lower bound)")

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.errorbar(n_values, mean_rmse, yerr=std_rmse, fmt='bo-', capsize=3,
                label=f'Empirical (α={alpha:.3f})')
    n_fit = np.linspace(20, 600, 100)
    ax.plot(n_fit, C * n_fit**(-alpha), 'r--',
            label=f'Fit: {C:.3f} × n^(-{alpha:.3f})')
    ax.set_xlabel('Training Set Size n')
    ax.set_ylabel('RMSE')
    ax.set_title('GP Metamodel Convergence Rate')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig('figures/convergence_rate.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved figures/convergence_rate.png")

    return {
        'alpha': float(alpha),
        'C': float(C),
        'r2_fit': float(r_value**2),
        'p_value': float(p_value),
        'n_values': n_values,
        'mean_rmse': mean_rmse.tolist(),
        'std_rmse': std_rmse.tolist()
    }


def verify_theorem3_concentration(n_bootstrap=1000):
    """
    Verify Theorem 3 (Sensitivity Concentration):
    Test that top-k parameters account for > α fraction of total variance,
    with bootstrap confidence intervals.
    """
    print("\n" + "=" * 60)
    print("Verifying Theorem 3: Sensitivity Concentration")
    print("=" * 60)

    # Load Sobol results
    with open('results/sobol_results.json', 'r') as f:
        sobol_data = json.load(f)

    ST = np.array([sobol_data['ST'][name] for name in [
        'interv_strength', 'data_comp', 'regularization', 'method_type',
        'model_scale', 'scu_density', 'rep_similarity', 'basin_width'
    ]])
    ST_conf = np.array([sobol_data['ST_conf'][name] for name in [
        'interv_strength', 'data_comp', 'regularization', 'method_type',
        'model_scale', 'scu_density', 'rep_similarity', 'basin_width'
    ]])

    param_names = list(sobol_data['ST'].keys())

    # Bootstrap: resample ST within confidence intervals
    rng = np.random.RandomState(42)
    concentration_k3 = []

    for _ in range(n_bootstrap):
        ST_sample = ST + rng.normal(0, ST_conf / 1.96, len(ST))
        ST_sample = np.maximum(ST_sample, 0)
        sorted_idx = np.argsort(ST_sample)[::-1]
        top3_frac = ST_sample[sorted_idx[:3]].sum() / ST_sample.sum()
        concentration_k3.append(top3_frac)

    concentration_k3 = np.array(concentration_k3)
    ci_low, ci_high = np.percentile(concentration_k3, [2.5, 97.5])

    print(f"\n  Top-3 concentration: {concentration_k3.mean():.4f} "
          f"[{ci_low:.4f}, {ci_high:.4f}] (95% CI)")
    print(f"  Pr(concentration > 0.70): {np.mean(concentration_k3 > 0.70):.4f}")
    print(f"  Pr(concentration > 0.80): {np.mean(concentration_k3 > 0.80):.4f}")

    # Test: model properties vs intervention parameters
    model_props = ['scu_density', 'rep_similarity', 'basin_width', 'model_scale']
    interv_params = ['interv_strength', 'data_comp', 'regularization', 'method_type']

    model_ST = sum(ST[param_names.index(p)] for p in model_props)
    interv_ST = sum(ST[param_names.index(p)] for p in interv_params)
    total_ST = ST.sum()

    print(f"\n  Model properties total ST: {model_ST:.4f} ({model_ST/total_ST:.3f})")
    print(f"  Intervention params total ST: {interv_ST:.4f} ({interv_ST/total_ST:.3f})")
    print(f"  Model/Intervention ratio: {model_ST/interv_ST:.2f}x")

    return {
        'concentration_mean': float(concentration_k3.mean()),
        'concentration_ci': [float(ci_low), float(ci_high)],
        'pr_above_70': float(np.mean(concentration_k3 > 0.70)),
        'pr_above_80': float(np.mean(concentration_k3 > 0.80)),
        'model_props_frac': float(model_ST / total_ST),
        'interv_params_frac': float(interv_ST / total_ST),
    }


def verify_theorem4_invariance(n_samples=20000):
    """
    Verify Theorem 4 (Invariance Zones):
    There exist measurable regions where |∂R/∂p_i| < δ for intervention
    parameters p_i (feature saturation).
    """
    print("\n" + "=" * 60)
    print("Verifying Theorem 4: Feature Saturation / Invariance Zones")
    print("=" * 60)

    sim = AlignmentSimulator(SimulatorConfig(seed=42))
    rng = np.random.RandomState(42)

    X = np.column_stack([
        rng.uniform(0, 1, (n_samples, 4)),
        rng.uniform(0.005, 0.03, n_samples),
        rng.uniform(0, 1, (n_samples, 3))
    ])

    h = 1e-5
    delta_values = [0.01, 0.02, 0.05, 0.1]
    param_labels = ['intervention_strength', 'data_composition',
                    'regularization', 'method_type']

    results = {}
    print("\n  Feature saturation fractions (|∂R/∂p_i| < δ):")
    for p_dim in range(4):
        X_plus = X.copy()
        X_minus = X.copy()
        X_plus[:, p_dim] = np.clip(X_plus[:, p_dim] + h, 0, 1)
        X_minus[:, p_dim] = np.clip(X_minus[:, p_dim] - h, 0, 1)

        dR = (sim.robustness(X_plus, noisy=False) - sim.robustness(X_minus, noisy=False))
        dR /= (X_plus[:, p_dim] - X_minus[:, p_dim] + 1e-10)

        for delta in delta_values:
            frac = np.mean(np.abs(dR) < delta)
            results[f'{param_labels[p_dim]}_delta{delta}'] = float(frac)

        print(f"  {param_labels[p_dim]:25s}: ", end='')
        for delta in delta_values:
            frac = results[f'{param_labels[p_dim]}_delta{delta}']
            print(f"δ={delta}: {frac:.3f}  ", end='')
        print()

    # Also check if saturation correlates with high intervention strength
    print("\n  Saturation conditional on high intervention strength (p1 > 0.7):")
    high_strength = X[:, 0] > 0.7
    for p_dim in [0]:
        X_plus = X.copy()
        X_minus = X.copy()
        X_plus[:, p_dim] = np.clip(X_plus[:, p_dim] + h, 0, 1)
        X_minus[:, p_dim] = np.clip(X_minus[:, p_dim] - h, 0, 1)
        dR = (sim.robustness(X_plus, noisy=False) - sim.robustness(X_minus, noisy=False))
        dR /= (X_plus[:, p_dim] - X_minus[:, p_dim] + 1e-10)

        for delta in delta_values:
            frac_all = np.mean(np.abs(dR) < delta)
            frac_high = np.mean(np.abs(dR[high_strength]) < delta)
            print(f"    δ={delta}: all={frac_all:.3f}, high_strength={frac_high:.3f}")
            results[f'saturation_conditional_delta{delta}'] = float(frac_high)

    return results


def main():
    all_results = {}

    all_results['theorem1'] = verify_theorem1_regularity()
    all_results['theorem2'] = verify_theorem2_gp_convergence(n_trials=5)
    all_results['theorem3'] = verify_theorem3_concentration()
    all_results['theorem4'] = verify_theorem4_invariance()

    with open('results/verification_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print("\n\nAll verification results saved to results/verification_results.json")

    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"  Theorem 1 (Regularity): Lipschitz constant ≈ {all_results['theorem1']['lipschitz_99pct']:.2f}, "
          f"connected in {all_results['theorem1']['connected_slices']}/{all_results['theorem1']['total_slices']} 2D slices")
    print(f"  Theorem 2 (GP Convergence): RMSE = O(n^(-{all_results['theorem2']['alpha']:.3f})), "
          f"R² of fit = {all_results['theorem2']['r2_fit']:.3f}")
    print(f"  Theorem 3 (Concentration): Top-3 = {all_results['theorem3']['concentration_mean']:.3f} "
          f"[{all_results['theorem3']['concentration_ci'][0]:.3f}, {all_results['theorem3']['concentration_ci'][1]:.3f}]")
    print(f"  Theorem 4 (Invariance): Feature saturation at δ=0.05 ranges "
          f"from {min(v for k,v in all_results['theorem4'].items() if 'delta0.05' in k and 'conditional' not in k):.3f} "
          f"to {max(v for k,v in all_results['theorem4'].items() if 'delta0.05' in k and 'conditional' not in k):.3f}")


if __name__ == '__main__':
    main()
