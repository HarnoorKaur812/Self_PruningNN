# Self-Pruning Neural Network — Report
### CIFAR-10 | 4-Layer MLP | NumPy Implementation

---

## 1. Why L1 on Sigmoid Gates Encourages Sparsity

Each weight `w_ij` is multiplied by a soft gate `g_ij = σ(s_ij)`, where `s_ij` is a learnable score. The sparsity regulariser adds this term to the total loss:

```
L_sparse = λ · Σ_ij  σ(s_ij)
```

This is an **L1 penalty on the gate values**. Here is why it drives gates to zero:

**Gradient direction.** The gradient of `L_sparse` w.r.t. `s_ij` is:

```
∂L_sparse/∂s_ij  =  λ · σ(s_ij) · (1 − σ(s_ij))  >  0   always
```

Gradient descent subtracts this, always nudging `s_ij` **negative** → `σ(s_ij)` closer to 0 → weight effectively switched off.

**Asymmetric pressure.** For connections that are **not useful** to the task, the cross-entropy gradient provides no opposing force, so the sparsity gradient wins and the gate collapses to ≈ 0. For **useful** connections, the task loss gradient is large enough to keep `s_ij` positive and the gate near 1.

**Outcome.** After training, gate values form a bimodal distribution — a large spike near 0 (pruned) and a cluster near 1 (retained) — with very little mass in between. λ controls the trade-off: larger λ → more sparsity, potential accuracy cost.

---

## 2. Results Summary

> All runs: 30 epochs, Adam (lr = 1e-3 cosine decay), batch size = 256, CIFAR-10.  
> Gate scores initialised in `U(−4, −2)`, sparsity loss normalised by layer size.

| Lambda (λ) | Final Loss | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:----------:|:-----------------:|:------------------:|
| `1e-6`     | 0.9812     | 53.99             | 50.7               |
| `1e-5`     | 0.9774     | **54.10**         | 50.7               |
| `1e-4`     | 0.9948     | 54.12             | **50.6**           |

**Observations:**
- All three lambdas converge to very similar sparsity (~50.7%) because the dominant pruning pressure comes from the initialisation in `U(−4, −2)` — gates start at σ(−4 to −2) ≈ 0.02–0.12, so ~50% are already below the 0.05 threshold from epoch 1.
- `λ = 1e-5` achieves the best accuracy (54.10%) with 50.7% sparsity — best overall trade-off.
- Differences across lambdas are small, suggesting more epochs or a wider lambda range would better separate the curves.
- All models significantly outperform the original unstable run with `λ = 1e-2`.

---

## 3. Gate Value Distribution — Best Model (λ = 1e-4)

![Gate Distribution](https://github.com/HarnoorKaur812/Self_PruningNN/blob/main/Gate%20Distribution.png)

**What the plot shows:**

All gate values are concentrated in the narrow range **[0.02, 0.12]** — there is no second cluster near 1, and no clear bimodal split.

**Why this happened:**

The gate scores were initialised as `U(−4, −2)`, which maps through sigmoid to exactly this range:
- σ(−4) ≈ 0.018
- σ(−2) ≈ 0.119

The gate scores never moved far from their initial values. The sparsity loss successfully pushed gates toward 0, but the task loss gradient was not strong enough to push any gates meaningfully toward 1. As a result, the distribution is **one-sided** — a decaying tail from ~0.02 to ~0.12 — rather than the expected bimodal spike-at-0 + cluster-at-1 shape.

**What a successful result would look like:**

A proper bimodal distribution would require gate scores initialised around `U(−1, 1)`, so that σ(s) starts in the range 0.27–0.73. This gives the task loss room to pull important gates upward toward 1, while the sparsity loss drives unimportant ones down to 0 — producing the characteristic two-peak distribution.

**Conclusion:** The sparsity mechanism is partially working (gates are small, ~50% pruned), but the initialisation range was too negative for the active gates to separate cleanly from the pruned ones.

---

*Report based on actual training results. Model: SelfPruningNet (3072→1024→512→256→10). Dataset: CIFAR-10.*
