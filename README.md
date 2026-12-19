# Tiny Loop: Controlled Comparison of Explicit, Looped, and DEQ Depth Paradigms

A minimal, strictly controlled CIFAR-10 benchmark comparing three depth paradigms using the **exact same `ResNetLayer`, stem, and classification head**:

- **Explicit** — weight-unshared, fixed depth
- **Looped** — weight-shared recurrence with $K$ steps
- **DEQ** — implicit fixed-point model with $K \to \infty$

All experiments are fully reproducible with one command, including checkpoints, raw metrics, and 300-DPI publication-ready figures.

---

## Highlights

- Strictly controlled architecture: every model shares the same `ResNetLayer(chan=32, inner_chan=64)`.
- Parameter efficiency: `Loop` and `DEQ` match a 5-layer explicit model with only $1\times$ block parameters.
- Memory wall: explicit/looped training scales as $O(K)$, while DEQ stays $O(1)$ (5.4× lower peak memory at $K=40$).
- Extrapolation behavior: Loop suffers from overthinking at $k=30$, while DEQ remains stable.

---

## Repository Structure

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
    ├── fig1_param_efficiency.png     # Fig 1: Parameter efficiency and convergence
    ├── fig2a_memory_wall.png         # Fig 2a: Training memory wall (O(K) vs O(1))
    ├── fig2b_overthinking.png        # Fig 2b: Extrapolation k=1..30
    └── fig3_deq_compute_cost.png     # Fig 3: DEQ compute cost and Anderson acceleration
