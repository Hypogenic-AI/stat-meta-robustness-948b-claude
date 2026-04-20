# Resources Catalog

## Summary
This document catalogs all resources gathered for the research project: **Statistical Metamodelling of Robustness Gaps in AI Alignment Interventions**. The research sits at the intersection of AI alignment robustness, representation engineering, loss landscape analysis, and statistical metamodelling.

## Papers
Total papers downloaded: 16

| # | Title | Authors | Year | File | Key Results |
|---|-------|---------|------|------|-------------|
| 1 | Safety Alignment Should Be Made More Than Just a Few Tokens Deep | Qi et al. | 2024 | papers/2406.05946_safety_alignment_depth.pdf | Shallow alignment: KL concentrated in first tokens; 6 steps → 87.9% ASR |
| 2 | Superficial Safety Alignment Hypothesis | Li & Kim | 2026 | papers/2410.10862_superficial_safety_alignment.pdf | SSAH: safety = binary classification; SCU = 1.3% of parameters |
| 3 | Mitigating the Alignment Tax of RLHF | Lin et al. | 2024 | papers/2309.06256_alignment_tax_rlhf.pdf | Model averaging achieves best alignment-forgetting Pareto front |
| 4 | Why LLM Safety Guardrails Collapse | Hsiung et al. | 2025 | papers/2506.05346_why_guardrails_collapse.pdf | Representation similarity predicts guardrail collapse |
| 5 | AI Alignment Survey | Ji et al. | 2023 | papers/2310.19852_ai_alignment_survey.pdf | RICE framework for alignment evaluation |
| 6 | Representation Engineering | Zou et al. | 2023 | papers/2310.01405_representation_engineering.pdf | RepE: population-level representations for AI transparency |
| 7 | Activation Engineering | Turner et al. | 2024 | papers/2308.10248_activation_engineering.pdf | ActAdd: lightweight inference-time steering via activation addition |
| 8 | RepEng Survey | Wehner et al. | 2025 | papers/2502.17601_repeng_survey.pdf | Survey of representation engineering methods |
| 9 | RepEng ICLR 2025 | — | 2025 | papers/2410.12299_repeng_iclr2025.pdf | Advanced representation engineering methods |
| 10 | Basin-Like Loss Landscape in LLMs | Chen et al. | 2026 | papers/2505.17646_loss_landscape_basins_llm.pdf | Basins in loss landscape; basin size bounds degradation |
| 11 | Mode Connectivity and Robustness | Zhao et al. | 2020 | papers/2005.00060_mode_connectivity_robustness.pdf | Mode connectivity relates to adversarial robustness |
| 12 | Private and Robust Offline Alignment | Zhou et al. | 2025 | papers/2505.15694_private_robust_alignment.pdf | Unified theory for RLHF/DPO robustness; O(1/√n) rates |
| 13 | Certified Robustness via Randomized Smoothing | Cohen et al. | 2019 | papers/1902.02918_randomized_smoothing.pdf | Randomized smoothing for robustness certification |
| 14 | Meta-Surrogate Benchmarking | Klein et al. | 2019 | papers/1905.12982_meta_surrogate_benchmarking.pdf | Generative meta-model for HPO task benchmarking |
| 15 | Online Merging Optimizers | — | 2024 | papers/2405.17931_online_merging_alignment.pdf | Dynamic merging for alignment-capability balance |
| 16 | Intrinsic Barriers to Alignment | — | 2025 | papers/2502.05934_intrinsic_barriers_alignment.pdf | Complexity analysis of alignment costs |

See papers/README.md for detailed descriptions.

## Prior Results Catalog
Key theorems and lemmas available for our analysis:

| Result | Source | Statement Summary | Used For |
|--------|--------|-------------------|----------|
| Shallow Alignment Shortcut | Qi et al., 2024 | Refusal prefix reduces base model harmfulness from ~70% to ~5% | Establishing token-depth robustness gap |
| Gradient Concentration | Qi et al., 2024 | Fine-tuning gradients concentrate in early token positions | Explaining vulnerability to few-step attacks |
| Basin Degradation Bound | Chen et al., 2026 | Worst-case degradation bounded by most-case basin size | Connecting landscape geometry to robustness |
| DPO Corruption Rate | Zhou et al., 2025 | O(1/√n) suboptimality under α-corruption | Theoretical convergence under noise |
| SCU Sparsity | Li & Kim, 2026 | Safety depends on ~1.3% of neurons | Structural basis of alignment fragility |
| SSAH Binary Classification | Li & Kim, 2026 | Safety alignment ≈ implicit binary classification | Simplifying robustness analysis |
| Alignment Tax Trade-off | Lin et al., 2024 | Model averaging achieves best Pareto front | Characterizing intervention trade-offs |
| Representation Similarity Risk | Hsiung et al., 2025 | High alignment-finetuning similarity → guardrail collapse (+10.33% ASR) | Predicting vulnerability from data properties |

## Computational Tools

| Tool | Purpose | Location | Notes |
|------|---------|----------|-------|
| SymPy | Symbolic computation | pip (installed) | Algebraic analysis of theoretical bounds |
| NumPy/SciPy | Numerical computation | pip (installed) | Matrix operations, optimization |
| scikit-learn | Gaussian process regression | pip (installed) | Surrogate model construction |
| matplotlib | Visualization | pip (installed) | Loss landscape and robustness gap visualization |
| NetworkX | Graph analysis | pip (installed) | Structural analysis of model components |

## Resource Gathering Notes

### Search Strategy
1. **Primary search**: Web search across arXiv, Semantic Scholar, and Google Scholar using queries spanning three core areas: (a) alignment robustness/brittleness, (b) representation engineering and feature analysis, (c) metamodelling and surrogate methods.
2. **Targeted searches**: Specific queries for shallow alignment, SSAH, alignment tax, loss landscape basins, activation steering, fine-tuning attacks, and Sobol sensitivity analysis.
3. **Citation chasing**: Following references from key papers (Qi et al., Li & Kim, Chen et al.) to find prerequisite results.

### Selection Criteria
- **Relevance score 3 (must-read)**: Papers directly addressing robustness of alignment interventions with quantitative analysis (Qi et al., Li & Kim, Chen et al., Zhou et al.)
- **Relevance score 2 (important)**: Papers on representation engineering, alignment tax, or metamodelling methodology (Zou et al., Turner et al., Lin et al., Klein et al., Hsiung et al.)
- **Relevance score 1 (background)**: Surveys, foundational robustness theory, and general alignment references (Ji et al., Cohen et al.)

### Challenges Encountered
- Paper-finder service was not running; all searches conducted via web search APIs.
- The field is rapidly evolving (multiple ICLR 2026 papers) — some results are very recent.
- No existing work directly addresses the metamodelling of alignment robustness gaps; this is a genuine research gap.

## Recommendations for Proof Construction

1. **Proof strategy**: Construct a Gaussian process metamodel $\mathcal{M}: (p, m) \mapsto R$ that maps alignment intervention parameters $p$ and model properties $m$ to a robustness metric $R$. Use Sobol sensitivity analysis on $\mathcal{M}$ to identify dominant factors. Characterize robustness gaps as level sets where $R < \epsilon$.

2. **Key prerequisites**: 
   - Per-token KL divergence analysis framework (Qi et al., 2024)
   - Reduction to logistic regression for theoretical analysis (Zhou et al., 2025)
   - Basin geometry characterization (Chen et al., 2026)
   - Structured pruning for identifying safety-critical parameters (Li & Kim, 2026)

3. **Computational tools**:
   - scikit-learn GaussianProcessRegressor for surrogate models
   - SALib (to install) for Sobol sensitivity indices
   - SymPy for algebraic manipulation of bounds
   - matplotlib for visualization of robustness landscapes

4. **Potential difficulties**:
   - High dimensionality of intervention parameter space
   - Non-smoothness of robustness metrics (0-1 benchmark scores)
   - Model-specificity of results may limit generalization
   - Computational cost of generating training data for metamodels (each point requires an alignment run)
