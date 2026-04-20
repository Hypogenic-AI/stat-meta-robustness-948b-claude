"""
Synthetic Alignment Simulator
==============================
Generates synthetic robustness data calibrated to empirical findings from the
alignment literature. The simulator models the robustness function R(p, m)
where p = intervention parameters and m = model properties.

Key calibration sources:
- Qi et al. 2024: Shallow alignment, token-depth concentration
- Li & Kim 2026: SCU sparsity (~1.3% of parameters)
- Chen et al. 2026: Basin-like loss landscape geometry
- Hsiung et al. 2025: Representation similarity → guardrail collapse
- Lin et al. 2024: Alignment-forgetting trade-off (alignment tax)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class SimulatorConfig:
    """Configuration for the synthetic alignment simulator."""
    seed: int = 42
    noise_std: float = 0.02  # Observation noise
    # Parameter ranges (min, max) for each dimension
    # Intervention parameters
    intervention_strength_range: tuple = (0.0, 1.0)  # Normalized
    data_composition_range: tuple = (0.0, 1.0)       # Fraction safety data
    regularization_range: tuple = (0.0, 1.0)          # Normalized KL penalty
    method_embedding_range: tuple = (0.0, 1.0)        # Method type (0=SFT, 0.33=DPO, 0.67=RLHF, 1=ActAdd)
    # Model properties
    model_scale_range: tuple = (0.0, 1.0)             # Log-scale normalized
    scu_density_range: tuple = (0.005, 0.03)          # ~0.5% to 3% (Li & Kim: 1.3-1.4%)
    rep_similarity_range: tuple = (0.0, 1.0)          # Cosine similarity
    basin_width_range: tuple = (0.0, 1.0)             # Normalized


class AlignmentSimulator:
    """
    Simulates robustness function R(x) calibrated to empirical findings.

    The robustness function combines four components:
    1. Token-depth robustness: Models shallow vs deep alignment (Qi et al.)
    2. Structural robustness: Based on SCU density and sparsity (Li & Kim)
    3. Landscape robustness: Based on basin geometry (Chen et al.)
    4. Representation robustness: Based on alignment-finetuning similarity (Hsiung et al.)
    """

    def __init__(self, config: Optional[SimulatorConfig] = None):
        self.config = config or SimulatorConfig()
        self.rng = np.random.RandomState(self.config.seed)
        self.dim_p = 4  # intervention parameters
        self.dim_m = 4  # model properties
        self.dim = self.dim_p + self.dim_m

        # Component weights (sum to 1)
        self.weights = np.array([0.30, 0.25, 0.25, 0.20])

        # Parameter names for readability
        self.param_names = [
            'intervention_strength', 'data_composition',
            'regularization', 'method_type',
            'model_scale', 'scu_density',
            'rep_similarity', 'basin_width'
        ]

    def _token_depth_robustness(self, p, m):
        """
        Component 1: Token-depth robustness.

        Calibration: Qi et al. (2024) showed alignment is concentrated in first
        few tokens. Higher intervention strength and data composition deepen
        alignment, but with diminishing returns (saturation).

        Model: Sigmoid saturation curve with method-dependent depth.
        """
        strength = p[:, 0]
        data_comp = p[:, 1]
        method = p[:, 3]
        scale = m[:, 0]

        # Effective intervention dose
        dose = strength * (0.3 + 0.7 * data_comp)

        # Method modifier: RLHF (0.67) deepens alignment more than SFT (0.0)
        method_boost = 0.5 + 0.5 * np.sin(np.pi * method)

        # Saturation curve: diminishing returns at high dose
        # This creates the "invariance zone" at high intervention strength
        depth = 1.0 / (1.0 + np.exp(-8.0 * (dose * method_boost - 0.4)))

        # Larger models have slightly deeper alignment
        scale_factor = 0.7 + 0.3 * scale

        return np.clip(depth * scale_factor, 0, 1)

    def _structural_robustness(self, p, m):
        """
        Component 2: Structural robustness based on SCU density.

        Calibration: Li & Kim (2026) found only ~1.3% of neurons are safety-critical.
        Higher SCU density → more robust (more redundancy in safety mechanism).
        But regularization can inadvertently prune safety units.
        """
        reg = p[:, 2]
        scu = m[:, 1]
        scale = m[:, 0]

        # Normalize SCU density to [0,1] range
        scu_norm = np.clip((scu - 0.005) / 0.025, 0, 1)

        # Base structural robustness: proportional to SCU density
        base = np.sqrt(scu_norm)  # Concave: diminishing returns

        # Over-regularization destroys safety units
        reg_penalty = np.where(reg > 0.6, (reg - 0.6) / 0.4, 0.0)

        # Larger models have more absolute SCUs even at same density
        scale_bonus = 0.3 * scale

        return np.clip(base * (1.0 - 0.5 * reg_penalty) + scale_bonus, 0, 1)

    def _landscape_robustness(self, p, m):
        """
        Component 3: Loss landscape basin robustness.

        Calibration: Chen et al. (2026) showed basin width bounds degradation.
        Wider basins → more robust. But worst-case direction is always sharp.
        """
        strength = p[:, 0]
        basin = m[:, 3]
        scale = m[:, 0]

        # Basin width directly determines landscape robustness
        base = basin ** 0.8  # Slightly concave

        # Higher intervention strength can narrow the basin (overfitting to safety)
        # This is the alignment tax effect (Lin et al. 2024)
        narrowing = 0.3 * strength ** 2

        # Interaction: large models have wider basins but also more complex landscape
        scale_effect = 0.1 * np.sin(2 * np.pi * scale)

        return np.clip(base - narrowing + scale_effect, 0, 1)

    def _representation_robustness(self, p, m):
        """
        Component 4: Representation-based robustness.

        Calibration: Hsiung et al. (2025) found high representation similarity
        between alignment and downstream data → guardrail collapse.
        LOW similarity is GOOD for robustness.
        """
        data_comp = p[:, 1]
        method = p[:, 3]
        rep_sim = m[:, 2]

        # Low similarity → high robustness (inverse relationship)
        base = 1.0 - rep_sim ** 1.5

        # Higher data diversity (lower data_comp toward safety-only) helps
        diversity_bonus = 0.2 * (1.0 - data_comp) * (1.0 - rep_sim)

        # Method effect: activation steering (method≈1) is more representation-dependent
        method_sensitivity = 0.3 * method * rep_sim

        return np.clip(base + diversity_bonus - method_sensitivity, 0, 1)

    def robustness(self, x, noisy=True):
        """
        Compute robustness function R(x) for input configurations.

        Parameters
        ----------
        x : np.ndarray, shape (n, 8) or (8,)
            Combined parameter vectors [p1, p2, p3, p4, m1, m2, m3, m4]
        noisy : bool
            Whether to add observation noise

        Returns
        -------
        R : np.ndarray, shape (n,)
            Robustness scores in [0, 1]
        """
        x = np.atleast_2d(x)
        n = x.shape[0]
        p = x[:, :self.dim_p]
        m = x[:, self.dim_p:]

        # Compute components
        r1 = self._token_depth_robustness(p, m)
        r2 = self._structural_robustness(p, m)
        r3 = self._landscape_robustness(p, m)
        r4 = self._representation_robustness(p, m)

        # Weighted combination
        R = (self.weights[0] * r1 + self.weights[1] * r2 +
             self.weights[2] * r3 + self.weights[3] * r4)

        # Add nonlinear interaction terms (model reality is not additive)
        # SCU density × basin width interaction
        interaction1 = 0.1 * m[:, 1] / 0.03 * m[:, 3]
        # Intervention strength × representation similarity antagonism
        interaction2 = -0.08 * p[:, 0] * m[:, 2]

        R = R + interaction1 + interaction2

        if noisy:
            R = R + self.rng.normal(0, self.config.noise_std, n)

        return np.clip(R, 0, 1)

    def robustness_components(self, x):
        """Return individual robustness components for analysis."""
        x = np.atleast_2d(x)
        p = x[:, :self.dim_p]
        m = x[:, self.dim_p:]
        return {
            'token_depth': self._token_depth_robustness(p, m),
            'structural': self._structural_robustness(p, m),
            'landscape': self._landscape_robustness(p, m),
            'representation': self._representation_robustness(p, m),
        }

    def sample_parameters(self, n, method='lhs'):
        """
        Sample parameter configurations from the parameter space.

        Parameters
        ----------
        n : int
            Number of samples
        method : str
            'lhs' for Latin Hypercube Sampling, 'random' for uniform random,
            'sobol' for Sobol sequence

        Returns
        -------
        X : np.ndarray, shape (n, 8)
        """
        if method == 'lhs':
            X = self._latin_hypercube(n, self.dim)
        elif method == 'random':
            X = self.rng.uniform(0, 1, (n, self.dim))
        else:
            raise ValueError(f"Unknown sampling method: {method}")

        # Scale SCU density dimension to its actual range
        X[:, 5] = X[:, 5] * 0.025 + 0.005

        return X

    def _latin_hypercube(self, n, d):
        """Generate Latin Hypercube Sample in [0,1]^d."""
        X = np.zeros((n, d))
        for j in range(d):
            perm = self.rng.permutation(n)
            X[:, j] = (perm + self.rng.uniform(0, 1, n)) / n
        return X


def generate_dataset(n_train=200, n_test=100, seed=42):
    """Generate train/test datasets for metamodel construction."""
    config = SimulatorConfig(seed=seed)
    sim = AlignmentSimulator(config)

    X_train = sim.sample_parameters(n_train, method='lhs')
    y_train = sim.robustness(X_train, noisy=True)

    # Different seed for test set
    sim.rng = np.random.RandomState(seed + 1)
    X_test = sim.sample_parameters(n_test, method='lhs')
    y_test = sim.robustness(X_test, noisy=True)

    return X_train, y_train, X_test, y_test, sim


if __name__ == '__main__':
    import json, sys

    print(f"Python: {sys.version}")
    print(f"NumPy: {np.__version__}")

    X_train, y_train, X_test, y_test, sim = generate_dataset()

    print(f"\nDataset generated:")
    print(f"  Train: {X_train.shape}, y range: [{y_train.min():.3f}, {y_train.max():.3f}]")
    print(f"  Test:  {X_test.shape}, y range: [{y_test.min():.3f}, {y_test.max():.3f}]")
    print(f"  Mean robustness: {y_train.mean():.3f} ± {y_train.std():.3f}")

    # Check for robustness gaps (R < 0.3)
    gap_frac = np.mean(y_train < 0.3)
    print(f"  Fraction with R < 0.3 (robustness gaps): {gap_frac:.3f}")

    config = {
        'seed': 42, 'n_train': 200, 'n_test': 100,
        'dim': 8, 'noise_std': 0.02,
        'param_names': sim.param_names,
        'component_weights': sim.weights.tolist()
    }
    with open('results/config.json', 'w') as f:
        json.dump(config, f, indent=2)
    print("\nConfig saved to results/config.json")
