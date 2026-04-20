# Research Plan: Statistical Metamodelling of Robustness Gaps in AI Alignment Interventions

## Motivation & Novelty Assessment

### Why This Research Matters
Alignment interventions (RLHF, DPO, SFT, activation steering) are the primary mechanism for making AI systems safe, yet they frequently produce unexpectedly weak or null results. Understanding *why* and *when* interventions fail is critical for building reliably aligned systems. Currently, each failure mode is studied in isolation (shallow alignment, alignment tax, basin collapse), with no unified predictive framework.

### Gap in Existing Work
Based on the literature review, the field has:
- Empirical characterizations of individual failure modes (Qi et al. 2024: shallow alignment; Li & Kim 2026: SCU sparsity; Chen et al. 2026: basin geometry)
- Theoretical bounds under restrictive assumptions (Zhou et al. 2025: linear reward models)
- Metamodelling methodology for HPO (Klein et al. 2019) but never applied to alignment robustness

**What's missing**: A unified mathematical framework that (1) defines robustness gaps formally, (2) relates them to measurable model/intervention properties, and (3) provides predictive metamodels with provable properties.

### Our Novel Contribution
We develop a mathematical framework for robustness gaps that:
1. Formalizes robustness gaps as regions in intervention-model parameter space using response surface theory
2. Proves that under regularity conditions, robustness gaps have measurable geometric structure (connected level sets, bounded Hausdorff dimension)
3. Shows that Gaussian process metamodels can predict robustness with quantifiable uncertainty
4. Derives sensitivity decomposition (Sobol-type) identifying dominant factors
5. Validates computationally on synthetic alignment scenarios calibrated to empirical findings

### Experiment Justification
- **Experiment 1 (Synthetic Alignment Simulator)**: Needed to generate controlled data where ground truth robustness is known, enabling metamodel validation without requiring actual LLM training runs
- **Experiment 2 (GP Metamodel Construction)**: Core contribution - build and validate the predictive framework
- **Experiment 3 (Sensitivity Analysis)**: Identify which parameters drive robustness gaps - critical for practical intervention design
- **Experiment 4 (Geometric Characterization)**: Prove and verify structural properties of robustness gap regions

## Research Question
Can null results from alignment interventions be predicted by statistical metamodels that capture the relationship between intervention parameters, model properties, and behavioral change resistance? What mathematical structures govern these "robustness gaps"?

## Hypothesis Decomposition

### Sub-hypothesis H1: Structural Regularity
Robustness gaps form geometrically regular regions in parameter space (connected, bounded, with smooth boundaries under appropriate metrics), not scattered random points.

### Sub-hypothesis H2: Predictability
A Gaussian process metamodel trained on a polynomial number of evaluations can predict robustness with RMSE < ε for specified ε, with the required sample size governed by the effective dimensionality of the robustness function.

### Sub-hypothesis H3: Sensitivity Concentration
The variance of the robustness function is concentrated in a low-dimensional subspace of the full parameter space (i.e., total Sobol indices are large for only a few parameters), reflecting the empirical finding that alignment depends on sparse mechanisms.

### Sub-hypothesis H4: Invariance Zones
There exist "invariance zones" - connected regions where the robustness metric is approximately constant despite varying intervention strength - corresponding to feature saturation in model representations.

## Proposed Methodology

### Approach
We take a mathematical approach grounded in:
1. **Response surface theory** for formalizing the robustness function R(p, m)
2. **Gaussian process regression** for metamodel construction with uncertainty quantification
3. **Sobol sensitivity analysis** for variance decomposition
4. **Level set theory** for geometric characterization of robustness gaps

### Experimental Steps

1. **Define the mathematical framework** (Phase 3a)
   - Formalize robustness function R: P × M → [0,1]
   - Define robustness gaps as sublevel sets
   - Establish regularity conditions based on literature

2. **Build synthetic alignment simulator** (Phase 3b)
   - Calibrate to empirical findings (shallow alignment, SCU sparsity, basin geometry)
   - Parameters: intervention strength, model scale proxy, data composition, method type
   - Output: robustness metric incorporating token-depth, basin width, SCU sensitivity

3. **Construct GP metamodel** (Phase 3c)
   - Latin hypercube sampling of parameter space
   - Fit GP with Matérn kernel (appropriate for potentially non-smooth functions)
   - Validate via cross-validation and holdout sets

4. **Sensitivity analysis** (Phase 3d)
   - Compute first-order and total Sobol indices via Saltelli sampling
   - Identify dominant parameters
   - Test concentration hypothesis

5. **Geometric analysis** (Phase 3e)
   - Characterize level sets of R
   - Compute invariance zone volumes
   - Test structural regularity

### Baselines
- Polynomial response surface (linear, quadratic) - classical metamodelling
- Random forest surrogate - non-parametric alternative
- Compare GP against these for prediction accuracy

### Evaluation Metrics
- GP prediction RMSE and R² on holdout data
- Coverage of 95% prediction intervals (calibration)
- Sobol index concentration ratio (sum of top-k indices / total)
- Invariance zone volume fraction

### Statistical Analysis Plan
- Bootstrap confidence intervals for all point estimates
- Permutation tests for significance of Sobol indices
- Cross-validation (5-fold) for metamodel accuracy
- α = 0.05 significance level with Bonferroni correction for multiple tests

## Expected Outcomes
- **Support for H1**: Robustness gaps form connected regions, not random scatter
- **Support for H2**: GP metamodel achieves R² > 0.8 with ~100-200 training points
- **Support for H3**: Top 3 parameters account for >70% of total variance
- **Support for H4**: Invariance zones occupy measurable fraction (>10%) of parameter space

## Timeline and Milestones
- Phase 0-1 (Planning): ~15 min ✓
- Phase 2 (Setup): ~10 min
- Phase 3 (Construction): ~90 min
  - Framework formalization: 20 min
  - Synthetic simulator: 25 min
  - GP metamodel: 20 min
  - Sensitivity analysis: 15 min
  - Geometric analysis: 10 min
- Phase 4 (Verification): ~30 min
- Phase 5 (Refinement): ~15 min
- Phase 6 (Documentation): ~20 min

## Potential Challenges
1. Synthetic simulator may not capture real-world complexity → document as limitation, calibrate carefully to empirical findings
2. GP may struggle with discontinuities in robustness → use Matérn 3/2 kernel, consider classification boundary
3. High-dimensional parameter space may require many samples → use active learning / Latin hypercube design
4. Sobol analysis requires many evaluations → leverage GP surrogate for cheap evaluation

## Success Criteria
1. Mathematical framework is well-defined with precise definitions
2. At least one non-trivial theorem proved about robustness gap structure
3. Computational experiments demonstrate metamodel viability
4. Sensitivity analysis reveals interpretable parameter importance
5. Results connect back to empirical findings from literature
