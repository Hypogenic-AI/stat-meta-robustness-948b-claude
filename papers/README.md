# Downloaded Papers

## Alignment Robustness and Brittleness

1. **Safety Alignment Should Be Made More Than Just a Few Tokens Deep** (2406.05946_safety_alignment_depth.pdf)
   - Authors: Qi, Panda, Lyu, Ma, Roy, Beirami, Mittal, Henderson
   - Year: 2024
   - arXiv: 2406.05946
   - Why relevant: Core paper on shallow safety alignment — demonstrates that alignment effects concentrate in first few output tokens, creating exploitable robustness gaps.

2. **Superficial Safety Alignment Hypothesis** (2410.10862_superficial_safety_alignment.pdf)
   - Authors: Li, Kim
   - Year: 2026 (ICLR 2026)
   - arXiv: 2410.10862
   - Why relevant: Formalizes safety alignment as implicit binary classification; identifies Safety Critical Units (~1.3% of parameters) and provides neuron-level anatomy of alignment.

3. **Mitigating the Alignment Tax of RLHF** (2309.06256_alignment_tax_rlhf.pdf)
   - Authors: Lin, Lin, Xiong, Diao, et al.
   - Year: 2024 (EMNLP 2024)
   - arXiv: 2309.06256
   - Why relevant: Characterizes alignment-forgetting trade-off (alignment tax) and proposes model averaging. Key for understanding robustness gaps in the capability dimension.

4. **Why LLM Safety Guardrails Collapse After Fine-tuning** (2506.05346_why_guardrails_collapse.pdf)
   - Authors: Hsiung, Pang, Tang, Song, Ho, Chen, Yang
   - Year: 2025
   - arXiv: 2506.05346
   - Why relevant: Shows representation similarity between alignment and fine-tuning data predicts guardrail collapse — a key statistical predictor of robustness gaps.

5. **AI Alignment: A Comprehensive Survey** (2310.19852_ai_alignment_survey.pdf)
   - Authors: Ji et al.
   - Year: 2023
   - arXiv: 2310.19852
   - Why relevant: Comprehensive survey establishing the RICE framework (Robustness, Interpretability, Controllability, Ethicality) for alignment evaluation.

## Representation Engineering and Activation Steering

6. **Representation Engineering: A Top-Down Approach to AI Transparency** (2310.01405_representation_engineering.pdf)
   - Authors: Zou, Phan, Chen, Campbell, et al.
   - Year: 2023
   - arXiv: 2310.01405
   - Why relevant: Foundational work on reading/writing model representations for safety-relevant concepts. Provides measurement tools for feature saturation and invariance.

7. **Steering Language Models With Activation Engineering** (2308.10248_activation_engineering.pdf)
   - Authors: Turner, Thiergart, Leech, Udell, Vazquez, Mini, MacDiarmid
   - Year: 2024
   - arXiv: 2308.10248
   - Why relevant: ActAdd technique for inference-time control. Relevant as an intervention whose dose-response curve can be metamodelled.

8. **Representation Engineering Survey** (2502.17601_repeng_survey.pdf)
   - Authors: Wehner et al.
   - Year: 2025
   - arXiv: 2502.17601
   - Why relevant: Comprehensive survey of representation engineering methods, comparison of approaches.

9. **Representation Engineering (ICLR 2025)** (2410.12299_repeng_iclr2025.pdf)
   - Year: 2025
   - arXiv: 2410.12299
   - Why relevant: Recent advances in representation engineering with improved steering methods.

## Loss Landscape and Robustness Theory

10. **Unveiling the Basin-Like Loss Landscape in Large Language Models** (2505.17646_loss_landscape_basins_llm.pdf)
    - Authors: Chen, Wei, Huang, Zhang, Dong, Zhu
    - Year: 2026 (ICLR 2026)
    - arXiv: 2505.17646
    - Why relevant: Key paper on basin structure in LLM loss landscapes — basin size bounds performance degradation, directly connecting landscape geometry to robustness.

11. **Bridging Mode Connectivity in Loss Landscapes and Adversarial Robustness** (2005.00060_mode_connectivity_robustness.pdf)
    - Authors: Zhao et al.
    - Year: 2020
    - arXiv: 2005.00060
    - Why relevant: Connects mode connectivity to adversarial robustness.

12. **A Unified Theoretical Analysis of Private and Robust Offline Alignment** (2505.15694_private_robust_alignment.pdf)
    - Authors: Zhou, Wu, Orabona
    - Year: 2025 (ICML 2025)
    - arXiv: 2505.15694
    - Why relevant: Rigorous theoretical framework for alignment robustness under corruption and privacy. Provides convergence rates and separation results.

13. **Certified Adversarial Robustness via Randomized Smoothing** (1902.02918_randomized_smoothing.pdf)
    - Authors: Cohen, Rosenfeld, Kolter
    - Year: 2019
    - arXiv: 1902.02918
    - Why relevant: Foundational robustness certification method, relevant to certifying alignment robustness.

## Metamodelling and Surrogate Methods

14. **Meta-Surrogate Benchmarking for Hyperparameter Optimization** (1905.12982_meta_surrogate_benchmarking.pdf)
    - Authors: Klein, Dai, Hutter, Lawrence, González
    - Year: 2019 (NeurIPS 2019)
    - arXiv: 1905.12982
    - Why relevant: Methodological template for metamodelling — generative meta-models over task distributions for efficient benchmarking.

## Alignment Optimization Methods

15. **Online Merging Optimizers for Boosting Rewards and Mitigating Tax in Alignment** (2405.17931_online_merging_alignment.pdf)
    - Year: 2024
    - arXiv: 2405.17931
    - Why relevant: Methods for dynamically balancing alignment and capability preservation.

16. **Intrinsic Barriers and Practical Pathways for Human-AI Alignment** (2502.05934_intrinsic_barriers_alignment.pdf)
    - Year: 2025
    - arXiv: 2502.05934
    - Why relevant: Complexity analysis of alignment showing that bounded rationality, memory, and theory of mind can exponentially increase alignment costs.
