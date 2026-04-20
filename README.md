# Statistical Metamodelling of Robustness Gaps in AI Alignment Interventions

A mathematical framework for predicting when and why AI alignment interventions produce null results, using Gaussian process metamodels and sensitivity analysis.

## Key Results

- **GP Metamodel**: Predicts alignment robustness with R² = 0.959 from only 200 evaluations, with 97% calibrated uncertainty coverage
- **Sensitivity Concentration**: Top 3 parameters (basin width, representation similarity, SCU density) explain 81.5% of variance in robustness outcomes
- **Model Properties Dominate**: Inherent model properties determine robustness 5x more than intervention design choices
- **Feature Saturation**: 62-98% of the parameter space exhibits near-zero marginal returns to individual intervention parameters, explaining "null results"

## Project Structure

```
├── REPORT.md              # Full research report with proofs and results
├── definitions.md         # Formal mathematical definitions and notation
├── planning.md            # Research plan and methodology
├── src/
│   ├── alignment_simulator.py   # Synthetic robustness function (calibrated to literature)
│   ├── metamodel.py             # GP metamodel construction and baseline comparison
│   ├── sensitivity_analysis.py  # Sobol sensitivity analysis
│   ├── geometric_analysis.py    # Robustness gap geometry characterization
│   └── verification.py          # Computational verification of theorems
├── results/
│   ├── config.json              # Experiment configuration
│   ├── metamodel_results.json   # GP and baseline evaluation metrics
│   ├── sobol_results.json       # Sobol sensitivity indices
│   ├── geometric_results.json   # Gap volume and connectivity results
│   └── verification_results.json # Theorem verification data
├── figures/
│   ├── metamodel_results.png    # GP predicted vs actual, residuals, sample efficiency
│   ├── sobol_analysis.png       # Sobol indices and cumulative variance
│   ├── geometric_analysis.png   # Robustness landscape, invariance zones, dose-response
│   └── convergence_rate.png     # GP convergence rate (log-log)
└── papers/                      # Reference papers (PDFs)
```

## Reproducing Results

```bash
# Setup
uv venv && source .venv/bin/activate
uv add numpy scipy sympy matplotlib scikit-learn networkx salib

# Run all experiments
python src/alignment_simulator.py   # Generate data
python src/metamodel.py             # Build GP metamodel
python src/sensitivity_analysis.py  # Sobol analysis
python src/geometric_analysis.py    # Geometric characterization
python src/verification.py          # Verify theorems
```

All experiments use seed=42 for reproducibility. Total runtime: ~5 minutes on CPU.

## Citation

See REPORT.md Section 10 for full references. Key papers: Qi et al. (2024), Li & Kim (2026), Chen et al. (2026), Zhou et al. (2025), Klein et al. (2019).
