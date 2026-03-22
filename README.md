# CLPM: Cohomological Lock Parameter Manifold Optimizer

CLPM is an experimental PyTorch optimizer designed to mitigate **Catastrophic Forgetting** in Continual Learning without using memory buffers (Zero-memory) or heavy statistical computations (like Fisher Information in EWC).

Instead of treating neural network parameters as a flat Euclidean space, CLPM forces the gradient updates to project onto a constrained topological subspace using a **1D Discrete Exterior Calculus (DEC)** framework.

## 🚀 The Core Idea
Standard optimizers (like AdamW) destroy old knowledge when the domain shifts. CLPM applies a topological anchor (an algebraic chain constraint) to the parameter manifold. 

The update rule utilizes a discrete codifferential $\delta_1(m)$ over a 1D chain complex of the flattened parameters:
$$p_{t+1} = p_t - \eta \left( g_t + \lambda \delta_1(m_t) \right)$$
where $m_t$ is the edge memory accumulating the discrete exterior derivative $d_0(g_t)$.

> **Mathematical Note:** Currently, CLPM flattens the weight matrices into a 1D chain. While this breaks the true permutation invariance of neural networks (acting more as an algebraic regularization than a true graph topology), empirical results show it significantly resists catastrophic forgetting compared to standard optimizers. Future work will extend this to true Graph Laplacian formulations.

## 📊 Benchmark: Split-FashionMNIST (Continual Learning)
We test the optimizer on a severe domain shift:
* **Task A:** FashionMNIST Classes 0~4
* **Task B:** FashionMNIST Classes 5~9

| Optimizer | Task A (Initial) | Task A (After Task B) | Task B (New) | Forgetting Drop |
|:----------|:-----------------|:----------------------|:-------------|:----------------|
| **AdamW** | ~94.20%          | 0.00%                 | ~88.72%      | -94.20%         |
| **CLPM** | ~87.60%          | **15.96%** | ~94.78%      | **-71.64%** |

*While AdamW suffers complete annihilation of past memory (0%), CLPM's algebraic constraint preserves structural knowledge without any data replay.*

## ⚙️ Usage

Just drop `clpm.py` into your project and use it like any PyTorch optimizer.

```python
from clpm import CLPMDEC

optimizer = CLPMDEC(
    model.parameters(), 
    lr=1e-3, 
    a=0.5,    # Memory accumulation rate
    b=1.0,    # Damping factor
    lam=1.0   # Topological anchor weight (Rigor)
)
