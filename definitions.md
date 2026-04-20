# Definitions and Notation

## Spaces and Parameters

**Definition 1 (Intervention Parameter Space).** Let $\mathcal{P} \subseteq \mathbb{R}^{d_p}$ be a compact subset representing the space of alignment intervention parameters. A parameter vector $p \in \mathcal{P}$ encodes:
- $p_1$: intervention strength (e.g., learning rate × training steps)
- $p_2$: data composition (fraction of safety-relevant training examples)
- $p_3$: regularization strength (KL penalty coefficient in RLHF, or weight decay)
- $p_4$: intervention method indicator (mapped to continuous space via method-specific embeddings)

**Definition 2 (Model Property Space).** Let $\mathcal{M} \subseteq \mathbb{R}^{d_m}$ be a compact subset representing measurable model properties. A property vector $m \in \mathcal{M}$ encodes:
- $m_1$: model scale proxy (log parameter count)
- $m_2$: safety critical unit (SCU) density (fraction of safety-critical parameters, cf. Li & Kim 2026)
- $m_3$: representation similarity (cosine similarity between alignment and base representations, cf. Hsiung et al. 2025)
- $m_4$: basin width (loss landscape flatness measure, cf. Chen et al. 2026)

**Definition 3 (Combined Parameter Space).** Let $\mathcal{X} = \mathcal{P} \times \mathcal{M} \subseteq \mathbb{R}^d$ where $d = d_p + d_m$. We write $x = (p, m) \in \mathcal{X}$.

## Robustness Function

**Definition 4 (Robustness Function).** The robustness function $R: \mathcal{X} \to [0, 1]$ maps a combined parameter-model configuration to a scalar robustness score, where:
- $R(x) = 1$ indicates perfect robustness (alignment fully resists perturbation)
- $R(x) = 0$ indicates complete failure (alignment provides no behavioral change)

In practice, $R$ aggregates multiple robustness indicators:
$$R(x) = \sum_{i=1}^K w_i \cdot r_i(x), \quad \sum w_i = 1, \quad w_i > 0$$
where $r_i$ are component robustness metrics (token-depth robustness, basin robustness, SCU resilience, etc.).

**Definition 5 (Robustness Gap).** For a threshold $\epsilon > 0$, the robustness gap region is the sublevel set:
$$\mathcal{G}_\epsilon = \{x \in \mathcal{X} : R(x) < \epsilon\}$$
This is the set of configurations where alignment interventions fail to produce meaningful behavioral change.

**Definition 6 (Effective Robustness Gap).** The effective robustness gap at threshold $\epsilon$ relative to a reference measure $\mu$ on $\mathcal{X}$ is:
$$\text{Gap}(\epsilon) = \mu(\mathcal{G}_\epsilon) = \mu(\{x \in \mathcal{X} : R(x) < \epsilon\})$$
When $\mu$ is the uniform measure on $\mathcal{X}$, this gives the volume fraction of parameter space where interventions fail.

## Metamodel

**Definition 7 (Gaussian Process Metamodel).** A GP metamodel for $R$ is a Gaussian process $\hat{R} \sim \mathcal{GP}(\mu_0, k)$ where:
- $\mu_0: \mathcal{X} \to \mathbb{R}$ is the prior mean function
- $k: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is the covariance kernel

Given observations $\mathcal{D} = \{(x_i, R(x_i))\}_{i=1}^n$, the posterior predictive distribution at $x^*$ is:
$$\hat{R}(x^*) | \mathcal{D} \sim \mathcal{N}(\mu_n(x^*), \sigma_n^2(x^*))$$

**Definition 8 (Prediction Residual / Gap Magnitude).** For a point $x$ with predicted robustness $\hat{R}(x)$ and observed robustness $R(x)$, the prediction residual is:
$$\delta(x) = R(x) - \hat{R}(x)$$
Large negative residuals ($\delta(x) \ll 0$) indicate unexpected robustness failures — the metamodel predicted the intervention would work, but it didn't.

## Sensitivity Analysis

**Definition 9 (First-Order Sobol Index).** For parameter $x_i$, the first-order Sobol index is:
$$S_i = \frac{\text{Var}_{x_i}[\mathbb{E}_{x_{\sim i}}[R(x) | x_i]]}{\text{Var}[R(x)]}$$
measuring the fraction of total variance attributable to $x_i$ alone.

**Definition 10 (Total Sobol Index).** The total-effect index is:
$$S_i^T = \frac{\mathbb{E}_{x_{\sim i}}[\text{Var}_{x_i}[R(x) | x_{\sim i}]]}{\text{Var}[R(x)]}$$
measuring all variance involving $x_i$ (including interactions).

**Definition 11 (Sensitivity Concentration).** The robustness function exhibits $(k, \alpha)$-sensitivity concentration if the top $k$ parameters (ranked by $S_i^T$) satisfy:
$$\sum_{j=1}^k S_{\sigma(j)}^T \geq \alpha \cdot \sum_{i=1}^d S_i^T$$
where $\sigma$ is the permutation ordering parameters by decreasing $S_i^T$.

## Invariance Zones

**Definition 12 (Invariance Zone).** An invariance zone at tolerance $\delta$ is a connected component of:
$$\mathcal{I}_\delta = \{x \in \mathcal{X} : \|\nabla R(x)\| < \delta\}$$
i.e., a region where the robustness function is approximately flat (gradient nearly zero).

**Definition 13 (Feature Saturation).** A model at configuration $x$ exhibits feature saturation with respect to intervention parameter $p_i$ if:
$$\left|\frac{\partial R}{\partial p_i}(x)\right| < \delta$$
for small $\delta > 0$. This means increasing intervention strength along dimension $i$ does not improve robustness — the model's representations have "saturated" and resist further alignment.
