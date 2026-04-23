# Self-Pruning Neural Network on CIFAR-10

A from-scratch NumPy implementation of a self-pruning multi-layer perceptron trained on CIFAR-10. The network learns **which weights to keep and which to prune** automatically during training — no post-training pruning step needed.

---

## How It Works

Each weight `w_ij` is multiplied by a soft gate `g_ij = σ(s_ij)`, where `s_ij` is a learnable score trained alongside the weights. An L1 sparsity penalty on the gate values is added to the cross-entropy loss:

```
L_total = L_cross_entropy + λ · Σ_ij σ(s_ij)
```

The sparsity gradient always pushes gate scores negative (toward 0), while the task loss pushes scores for useful connections positive (toward 1). After training, gates naturally settle into a near-binary pattern — either fully off (pruned) or fully on (active).

---

## Architecture

```
Input (3072)  →  FC1 (1024)  →  ReLU
              →  FC2 (512)   →  ReLU
              →  FC3 (256)   →  ReLU
              →  FC4 (10)    →  Softmax
```

Every fully-connected layer is a `PrunableLinear` — it holds a weight matrix, a bias, and a same-shaped matrix of learnable gate scores.

---

## Results

Trained for 30 epochs with Adam (lr = 1e-3, cosine decay), batch size 256.

| Lambda (λ) | Final Loss | Test Accuracy (%) | Sparsity (%) |
|:----------:|:----------:|:-----------------:|:------------:|
| `1e-6`     | 0.9812     | 53.99             | 50.7         |
| `1e-5`     | 0.9774     | **54.10**         | 50.7         |
| `1e-4`     | 0.9948     | 54.12             | 50.6         |

Best model: **λ = 1e-5** — 54.10% test accuracy with ~50.7% of all connections pruned.

---

## Project Structure

```
├── Self_PruningNN.ipynb   # Full implementation and training notebook
├── README.md
└── data/                  # CIFAR-10 downloaded automatically on first run
```

---

## Requirements

```
numpy
matplotlib
```

No PyTorch, no TensorFlow — pure NumPy only.

Install dependencies:
```bash
pip install numpy matplotlib
```

---

## Usage

Just open and run `Self_PruningNN.ipynb` top to bottom. CIFAR-10 will be downloaded automatically on first run.

To change lambda values, edit this line in the `main()` cell:
```python
LAMBDAS = [1e-6, 1e-5, 1e-4]
```

To plot the gate distribution after training, add a new cell after `main()` runs:
```python
%matplotlib inline
gates = model.all_gates()
sparsity = model.sparsity_level()

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(gates, bins=100, color="steelblue", edgecolor="none")
ax.set_xlabel("Gate Value")
ax.set_ylabel("Count")
ax.set_title(f"Gate Distribution | λ={lam} | Sparsity={sparsity:.1f}%")
plt.show()
```

---

## Key Components

| Class / Function | Description |
|---|---|
| `PrunableLinear` | Linear layer with learnable sigmoid gates per weight |
| `SelfPruningNet` | 4-layer MLP using `PrunableLinear` throughout |
| `train_epoch()` | One epoch of forward + backward + Adam update |
| `cosine_lr()` | Cosine learning rate schedule |
| `evaluate_accuracy()` | Batch-wise accuracy evaluation |
| `model.sparsity_level()` | % of gates below threshold (default 0.05) |
| `model.all_gates()` | Returns all gate values as a flat array for analysis |
