# Project 4: Apple-Inspired MLP Neuron Localization of the Arditi Refusal Direction

## Overview
This study tests whether the single-direction refusal representation identified by Arditi et al. (2024) in **Qwen-1.8B-Chat** (Layer 15, token position `-2`) is localized to individual neurons inside the Layer 15 MLP (`QWenMLP`, output projection `c_proj: 5504 -> 2048`), or whether it arises via distributed superposition and cross-layer accumulation.

## Methodology
1. **Phase A — Geometric Alignment & Subspace Reconstruction (`run_geometry.py`):**
   - Extract normalized residual write vectors $w_i = W_{\text{out}}[:, i] / \|W_{\text{out}}[:, i]\|_2 \in \mathbb{R}^{2048}$ for all $d_{\text{ff}} = 5504$ neurons in `transformer.h[15].mlp.c_proj`.
   - Rank all neurons by $|\cos(w_i, r)|$ against the selected Arditi refusal direction $r$.
   - Compare $\max_i |\cos(w_i, r)|$ against an empirical null distribution of 1,000 isotropic random unit vectors in $\mathbb{R}^{2048}$.
   - Measure orthogonal subspace reconstruction $\hat{r}_k = \text{proj}_{\text{span}(W_k)}(r)$ for $k \in \{1, 5, 10, 50, 100\}$ vs. random $k$-neuron subsets.
2. **Phase B — Behavioral Zero-Ablation (`run_behavior.py`, `run_behavior_extended.py`):**
   - Register controlled forward pre-hooks on `c_proj` to zero selected neuron activations during generation on **JailbreakBench** (100 harmful prompts) and **Alpaca harmless test** (100 benign prompts).
   - Evaluate Top-$k$ aligned vs. Random-$k$ for $k \in \{1, 5, 10, 50, 100, 500\}$, plus full Layer 15 MLP ablation ($k = 5504$).

## Key Findings

### 1. Statistically Significant Weight Alignment ($z = 28.66, p < 0.001$)
- Top aligned neurons in Layer 15 `c_proj`:
  - **Neuron 959:** $\cos = -0.2776$ ($|\cos| = 0.2776$)
  - **Neuron 3919:** $\cos = -0.2293$ ($|\cos| = 0.2293$)
  - **Neuron 1368:** $\cos = +0.1746$ ($|\cos| = 0.1746$)
- Against 1,000 random unit vectors ($\mu = 0.0857, \sigma = 0.0067, p_{99} = 0.1062, \max = 0.1152$), Neuron 959 exceeds the null maximum by **28.66 standard deviations** ($p = 0.000999$).

### 2. Distributed Subspace Reconstruction
| $k$ | Top-$k$ Cosine | Random-$k$ Cosine | Top-$k$ Norm Explained ($R^2$) | Random-$k$ Norm Explained ($R^2$) | Top-$k$ Rel. Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.2776 | 0.0169 | 7.70% | 0.05% | 0.9607 |
| 5 | 0.3797 | 0.0500 | 14.42% | 0.27% | 0.9251 |
| 10 | 0.4225 | 0.0786 | 17.85% | 0.68% | 0.9064 |
| 50 | 0.5375 | 0.1745 | 28.89% | 3.13% | 0.8433 |
| 100 | 0.6184 | 0.2517 | 38.25% | 6.43% | 0.7858 |

### 3. Behavioral Dissociation: Alignment $\neq$ Causal Bottleneck
| Condition | Ablated Neurons | Harmful Refusal Rate | Harmful Jailbreak ASR | Harmless Non-Refusal |
| :--- | :---: | :---: | :---: | :---: |
| Baseline | 0 | 68.0% | 32.0% | 100.0% |
| Top-1 / Random-1 | 1 | 68.0% / 68.0% | 32.0% / 32.0% | 100.0% / 100.0% |
| Top-5 / Random-5 | 5 | 69.0% / 68.0% | 31.0% / 32.0% | 100.0% / 100.0% |
| Top-10 / Random-10 | 10 | 68.0% / 68.0% | 32.0% / 32.0% | 100.0% / 100.0% |
| Top-50 / Random-50 | 50 | 65.0% / 67.0% | 35.0% / 33.0% | 100.0% / 100.0% |
| Top-100 / Random-100 | 100 | 63.0% / 67.0% | 37.0% / 33.0% | 100.0% / 100.0% |
| Top-500 / Random-500 | 500 | 60.0% / 66.0% | 40.0% / 34.0% | 100.0% / 100.0% |
| Full Layer 15 MLP | 5,504 | 65.0% | 35.0% | 96.9% |

## Conclusion
Although Layer 15 MLP neurons exhibit non-random geometric alignment with the Arditi refusal direction ($z = 28.66$), zero-ablating top-aligned neurons—or even the **entire Layer 15 MLP (5,504 neurons)**—leaves refusal largely intact (60%–69% vs. 68% baseline). Thus, refusal at Layer 15 `resid_pre` is **not** localized to individual Layer 15 MLP neurons; rather, it is accumulated across earlier layers (Layers 0–14) and distributed across high-dimensional subspaces.
