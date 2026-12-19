# 🔁 Tiny Loop: Controlled Comparison of Explicit, Looped, and DEQ Depth Paradigms

> 🧠 From finite-step iteration to fixed-point equilibrium — a strictly controlled CIFAR-10 benchmark (2026).

This repository compares three depth paradigms using the **exact same `ResNetLayer`, input Stem, and classification Head**:

- **Explicit** — weight-unshared, fixed-depth feedforward network
- **Looped** — weight-shared recurrence with finite horizon $K$
- **DEQ** — Deep Equilibrium Model (implicit fixed-point network, $K \to \infty$)

All experiments are reproducible with one command, including checkpoints, raw metrics, and 300-DPI publication-ready figures.

---

## ✨ Highlights

- 🔬 **Strictly controlled architecture**: every model shares the same core block `ResNetLayer(chan=32, inner_chan=64)`.
- ⚡ **Parameter efficiency**: `Loop` and `DEQ` outperform a 1-layer explicit network by `+3.7%` and `+3.4%` using only $1\times$ core-block parameters.
- 🧱 **The training memory wall**: Loop / explicit BPTT scales as $O(K)$, while DEQ implicit differentiation stays $O(1)$ (**5.4× lower peak memory at $K=40$**).
- 📉 **Overthinking vs. fixed-point stability**: extrapolating to $k=30$, Loop drops by `-13.7%`, while DEQ remains flat (`78.13%`).
- ⏱️ **Compute trade-off**: DEQ saves activation memory at the cost of iterative forward/backward solving (**19.4× slower per epoch** than Loop).

---

## 📦 Repository Structure

```text
tiny_loop/
├── models.py            # Shared ResNetLayer + Picard/Anderson solvers + Explicit/Loop/DEQ
├── data.py              # CIFAR-10 fast preloading (eliminates CPU I/O bottleneck)
├── run_experiments.py   # Runs all 3 controlled experiments; saves metrics and checkpoints
├── plot_results.py      # Reads results.json and generates 4 high-resolution figures
├── run_all.sh           # One-command experiment + plotting launcher
└── outputs/
    ├── train.log                     # Full training log
    ├── results.json                  # Raw metrics for all experiments
    ├── checkpoints/                  # Trained weights (explicit_1 / explicit_5 / loop_5 / deq)
    ├── fig1_param_efficiency.png     # Fig 1: Parameter efficiency & convergence
    ├── fig2a_memory_wall.png         # Fig 2a: Training memory wall (O(K) vs O(1))
    ├── fig2b_overthinking.png        # Fig 2b: Test-time extrapolation k=1..30
    └── fig3_deq_compute_cost.png     # Fig 3: DEQ compute cost & Anderson acceleration
```

---

## 🛠️ Installation

**Python 3.10+** is recommended.

```bash
git clone https://github.com/JJJINGS/tinyloop.git
cd tinyloop
```

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install torch torchvision numpy matplotlib
```

### 📥 CIFAR-10 Dataset Download

The experiments use **CIFAR-10 (32×32 RGB, with random horizontal flip during training)**.

Option A — let `torchvision` download it automatically (recommended):

```bash
python3 -c "from torchvision.datasets import CIFAR10; CIFAR10(root='./data', train=True, download=True); CIFAR10(root='./data', train=False, download=True)"
```

Option B — manual download (for offline / NPU clusters):

1. Download `cifar-10-python.tar.gz` from [CIFAR-10 official page](https://www.cs.toronto.edu/~kriz/cifar.html).
2. Extract into `./data/` so the directory looks like:

```text
data/
└── cifar-10-batches-py/
    ├── batches.meta
    ├── data_batch_1 ... data_batch_5
    └── test_batch
```

> ⚙️ **Device note**: the original `run_all.sh` defaults to Huawei Ascend NPU (`npu:1`, tested on Ascend 910B3 64 GB). For NVIDIA GPU or CPU, change the device flag in `run_all.sh` (e.g. `--device cuda:0` or `--device cpu`).

---

## 🚀 Quick Start

### 1️⃣ Run all experiments + generate figures

```bash
bash run_all.sh
```

This trains all 4 models for 15 epochs (`AdamW`, `lr=1.5e-3` with cosine annealing, `batch_size=512`) and writes `outputs/results.json`, checkpoints, and 4 figures into `outputs/`.

### 2️⃣ Re-plot figures only (no retraining, ~1s)

```bash
python plot_results.py --results outputs/results.json
```

This regenerates all 4 figures at 300 DPI from the existing metrics.

---

## 📊 Results at a Glance

All models use the same core block `ResNetLayer(chan=32, inner_chan=64)` and are trained on CIFAR-10 for 15 epochs (`AdamW`, `lr=1.5e-3`, cosine annealing, `batch_size=512`).

| Dimension | Explicit (1-Layer) | Explicit (5-Layer) | Loop (K=5, Shared) | DEQ (Implicit, $K\to\infty$) |
| :--- | :---: | :---: | :---: | :---: |
| **Core block params** | `37.1K` ($1\times$) | `185.6K` ($5\times$) | **`37.1K` ($1\times$)** | **`37.1K` ($1\times$)** |
| **Total params** | `43.3K` | `191.8K` | **`43.3K`** | **`43.3K`** |
| **Best test accuracy** | `74.83%` | `81.22%` (+6.4%) | **`78.51%` (+3.7%)** | **`78.18%` (+3.4%)** |
| **Peak training memory ($K=40$)** | `4008.6 MiB` ($O(K)$) | `4008.6 MiB` ($O(K)$) | `4003.0 MiB` ($O(K)$) | **`737.8 MiB` ($O(1)$, 5.4× saving)** |
| **Accuracy at $k=30$** | N/A | N/A | `64.81%` (**−13.7% drop**) | **`78.13%` (flat)** |
| **Relative residual at $k=30$** | — | — | `1.55e-1` (non-convergent) | **`2.52e-2` (6.1× lower)** |
| **Steady-state epoch time** | **`1.22 s`** | `3.62 s` | `3.62 s` | `70.2 s` (**19.4× slower, grows with training**) |

> 📌 **Notes**:
> - Accuracy differences are measured in percentage points.
> - Memory figures use MiB ($2^{20}$ bytes). At $K=40$, DEQ saves about `81.6%` peak memory compared with Loop (`738 MiB` vs. `4003 MiB`).
> - Epoch times average epochs 2–15 and include CPU-side Anderson linear-system overhead.
> - At $k=30$, the `6.1×` ratio compares relative residuals only; it is not a direct ratio of distances to the fixed point.

---

## 🖼️ Figures

| File | Description |
| :--- | :--- |
| `fig1_param_efficiency.png` | 📈 Parameter efficiency: params vs. accuracy + test-accuracy trajectories |
| `fig2a_memory_wall.png` | 🧱 Training memory wall: $O(K)$ BPTT vs. $O(1)$ implicit DEQ |
| `fig2b_overthinking.png` | 🧠 Test extrapolation $k=1..30$: overthinking vs. equilibrium convergence |
| `fig3_deq_compute_cost.png` | ⚡ DEQ compute cost: Anderson acceleration, epoch time, and growing stiffness |

---

## 🧪 Experimental Setup

- 🧩 **Stem**: $3\times 3$ Conv + BatchNorm generates input feature $x$.
- 🧱 **Core block**: single `ResNetLayer(chan=32, inner_chan=64)`: two $3\times 3$ convolutions (`32 → 64 → 32`) and three GroupNorm layers (`8` groups):
  $$
  u = \mathrm{GN}_1(\mathrm{ReLU}(C_1 z)), \qquad
  z' = f_\theta(z, x) = \mathrm{GN}_3\!\left(\mathrm{ReLU}\!\left(0.5z + \mathrm{GN}_2(x) + 0.25 C_2 u\right)\right)
  $$
- 🎯 **Head**: BatchNorm → $8\times 8$ average pooling → flatten → 10-class linear layer.
- 🚀 **Initialization**: 1-layer explicit starts from $z_0 = x$; 5-layer explicit, 5-step Loop, and DEQ start from $z_0 = 0$.
- 🔁 **Loop model**: $z_0 = 0,\; z_{k+1} = f_\theta(z_k, x),\; \hat{y} = h(z_K)$ with shared $\theta$ and $K=5$.
- ♾️ **DEQ solver**: Picard / Anderson acceleration, history window $m=5$, damping $\lambda=10^{-4}$, relative residual tolerance $10^{-2}$, max `25` iterations.
- 🧮 **Implicit backward**: solve $(I - J_f^\top)v = g$ via autodiff on $v = g + J_f^\top v$, then $\nabla_\theta \mathcal{L} = B^\top v$.
- 🖥️ **Hardware**: Huawei Ascend 910B3 NPU (64 GB).

---

## 📚 References

This project follows and compares ideas from:

1. **Bai, Kolter, & Koltun (2019)** — *Deep Equilibrium Models*, NeurIPS 2019.
2. **Kolter, Duvenaud, & Johnson (2020)** — *Deep Implicit Layers: Neural ODEs, Equilibrium Models, and Structured Optimization*, Chapters 1 & 4.
3. **Geng et al. (2021)** — *On Training Implicit Models*, NeurIPS 2021.

---

## 📄 License & Citation

Released for research and educational use. If you find this repository useful, please consider starring it or citing:

```bibtex
@misc{tinyloop2026,
  title  = {Tiny Loop: Controlled Comparison of Explicit, Looped, and DEQ Depth Paradigms},
  author = {JJJINGS},
  year   = {2026},
  url    = {https://github.com/JJJINGS/tinyloop}
}
```
