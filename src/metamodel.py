"""
Gaussian Process Metamodel for Robustness Prediction
=====================================================
Constructs GP surrogate models for the robustness function R(x),
validates prediction accuracy, and compares against baselines.
"""

import numpy as np
import json
import sys
from pathlib import Path
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel, ConstantKernel
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from alignment_simulator import generate_dataset, AlignmentSimulator, SimulatorConfig


def build_gp_metamodel(X_train, y_train):
    """Build GP metamodel with Matern kernel (appropriate for potentially non-smooth R)."""
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) *
        Matern(length_scale=np.ones(X_train.shape[1]), nu=2.5,
               length_scale_bounds=(1e-3, 1e2)) +
        WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 1e-1))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel, n_restarts_optimizer=10, random_state=42, alpha=1e-6
    )
    gp.fit(X_train, y_train)
    return gp


def build_baselines(X_train, y_train):
    """Build baseline metamodels for comparison."""
    # Polynomial response surface (degree 2)
    poly = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=True)),
        ('ridge', Ridge(alpha=1.0))
    ])
    poly.fit(X_train, y_train)

    # Random Forest
    rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)

    return {'polynomial_d2': poly, 'random_forest': rf}


def evaluate_model(model, X_test, y_test, name='Model'):
    """Evaluate metamodel on test set."""
    if hasattr(model, 'predict') and 'return_std' in model.predict.__code__.co_varnames:
        y_pred, y_std = model.predict(X_test, return_std=True)
    else:
        y_pred = model.predict(X_test)
        y_std = None

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    residuals = y_test - y_pred

    result = {
        'name': name, 'rmse': rmse, 'r2': r2,
        'residual_mean': residuals.mean(),
        'residual_std': residuals.std(),
        'max_abs_error': np.max(np.abs(residuals))
    }

    # Calibration check for GP
    if y_std is not None:
        in_95ci = np.mean(np.abs(residuals) < 1.96 * y_std)
        result['ci95_coverage'] = in_95ci
        result['mean_pred_std'] = y_std.mean()

    return result, y_pred, y_std


def cross_validate(X_train, y_train):
    """5-fold cross-validation for GP metamodel."""
    kernel = (
        ConstantKernel(1.0) *
        Matern(length_scale=np.ones(X_train.shape[1]), nu=2.5) +
        WhiteKernel(noise_level=1e-3)
    )
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, random_state=42)
    scores = cross_val_score(gp, X_train, y_train, cv=5, scoring='r2')
    return scores


def run_sample_efficiency_study(sim, n_values=None):
    """Test how metamodel accuracy scales with training set size."""
    if n_values is None:
        n_values = [30, 50, 100, 150, 200, 300, 500]

    # Fixed test set
    sim.rng = np.random.RandomState(999)
    X_test = sim.sample_parameters(200, method='lhs')
    y_test = sim.robustness(X_test, noisy=True)

    results = []
    for n in n_values:
        sim.rng = np.random.RandomState(42)
        X_train = sim.sample_parameters(n, method='lhs')
        y_train = sim.robustness(X_train, noisy=True)

        gp = build_gp_metamodel(X_train, y_train)
        y_pred = gp.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        results.append({'n': n, 'rmse': rmse, 'r2': r2})
        print(f"  n={n:4d}: RMSE={rmse:.4f}, R²={r2:.4f}")

    return results


def plot_results(y_test, y_pred_gp, y_std_gp, y_pred_poly, y_pred_rf,
                 sample_results, param_names):
    """Generate all metamodel plots."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. Predicted vs actual (GP)
    ax = axes[0, 0]
    ax.errorbar(y_test, y_pred_gp, yerr=1.96 * y_std_gp, fmt='o', alpha=0.4,
                markersize=3, elinewidth=0.5, label='GP ± 95% CI')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfect prediction')
    ax.set_xlabel('True Robustness R(x)')
    ax.set_ylabel('Predicted Robustness')
    ax.set_title('GP Metamodel: Predicted vs True')
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # 2. Model comparison
    ax = axes[0, 1]
    residuals_gp = y_test - y_pred_gp
    residuals_poly = y_test - y_pred_poly
    residuals_rf = y_test - y_pred_rf
    ax.hist(residuals_gp, bins=25, alpha=0.5, label='GP', density=True)
    ax.hist(residuals_poly, bins=25, alpha=0.5, label='Polynomial', density=True)
    ax.hist(residuals_rf, bins=25, alpha=0.5, label='Random Forest', density=True)
    ax.set_xlabel('Prediction Residual')
    ax.set_ylabel('Density')
    ax.set_title('Residual Distributions')
    ax.legend(fontsize=8)
    ax.axvline(0, color='k', linestyle='--', lw=0.5)

    # 3. Sample efficiency
    ax = axes[1, 0]
    ns = [r['n'] for r in sample_results]
    r2s = [r['r2'] for r in sample_results]
    rmses = [r['rmse'] for r in sample_results]
    ax.plot(ns, r2s, 'bo-', label='R²')
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('R²', color='b')
    ax.tick_params(axis='y', labelcolor='b')
    ax.set_title('Sample Efficiency')
    ax2 = ax.twinx()
    ax2.plot(ns, rmses, 'rs-', label='RMSE')
    ax2.set_ylabel('RMSE', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax.axhline(0.8, color='b', linestyle=':', alpha=0.5)
    ax.legend(loc='center left', fontsize=8)
    ax2.legend(loc='center right', fontsize=8)

    # 4. GP uncertainty vs error
    ax = axes[1, 1]
    ax.scatter(y_std_gp, np.abs(residuals_gp), alpha=0.4, s=10)
    ax.plot([0, y_std_gp.max()], [0, 1.96 * y_std_gp.max()], 'r--',
            label='1.96σ boundary', lw=1)
    ax.set_xlabel('GP Predicted Std Dev')
    ax.set_ylabel('Absolute Error')
    ax.set_title('Uncertainty Calibration')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('figures/metamodel_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved figures/metamodel_results.png")


def main():
    print("=" * 60)
    print("GP Metamodel Construction and Validation")
    print("=" * 60)

    # Generate data
    X_train, y_train, X_test, y_test, sim = generate_dataset(n_train=200, n_test=100)
    param_names = sim.param_names

    print(f"\nTrain: n={len(y_train)}, Test: n={len(y_test)}")

    # Build models
    print("\n--- Building GP metamodel ---")
    gp = build_gp_metamodel(X_train, y_train)
    print(f"Optimized kernel: {gp.kernel_}")

    print("\n--- Building baselines ---")
    baselines = build_baselines(X_train, y_train)

    # Evaluate all models
    print("\n--- Model Evaluation ---")
    results = {}

    gp_result, y_pred_gp, y_std_gp = evaluate_model(gp, X_test, y_test, 'GP (Matern 2.5)')
    results['gp'] = gp_result
    print(f"  GP:         RMSE={gp_result['rmse']:.4f}, R²={gp_result['r2']:.4f}, "
          f"95% CI coverage={gp_result.get('ci95_coverage', 'N/A'):.3f}")

    for name, model in baselines.items():
        res, y_pred, _ = evaluate_model(model, X_test, y_test, name)
        results[name] = res
        print(f"  {name:15s}: RMSE={res['rmse']:.4f}, R²={res['r2']:.4f}")

    # Cross-validation
    print("\n--- 5-Fold Cross-Validation (GP) ---")
    cv_scores = cross_validate(X_train, y_train)
    print(f"  CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    results['cv_r2_mean'] = cv_scores.mean()
    results['cv_r2_std'] = cv_scores.std()

    # Sample efficiency study
    print("\n--- Sample Efficiency Study ---")
    sample_results = run_sample_efficiency_study(sim)

    # GP length scales (interpretable as feature importance)
    kernel_params = gp.kernel_.get_params()
    print("\n--- GP Kernel Analysis ---")
    print(f"  Full kernel: {gp.kernel_}")

    # Save results
    save_results = {
        'gp': {k: float(v) if isinstance(v, (np.floating, float)) else v
               for k, v in gp_result.items()},
        'baselines': {name: {k: float(v) if isinstance(v, (np.floating, float)) else v
                             for k, v in res.items()}
                      for name, res in results.items() if name not in ['gp', 'cv_r2_mean', 'cv_r2_std']},
        'cv_r2_mean': float(cv_scores.mean()),
        'cv_r2_std': float(cv_scores.std()),
        'sample_efficiency': [{k: float(v) for k, v in r.items()} for r in sample_results]
    }

    with open('results/metamodel_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print("\nResults saved to results/metamodel_results.json")

    # Plot
    y_pred_poly = baselines['polynomial_d2'].predict(X_test)
    y_pred_rf = baselines['random_forest'].predict(X_test)
    plot_results(y_test, y_pred_gp, y_std_gp, y_pred_poly, y_pred_rf,
                 sample_results, param_names)

    return gp, results


if __name__ == '__main__':
    gp, results = main()
