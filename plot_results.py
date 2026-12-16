"""
tiny_loop/plot_results.py
读取 outputs/results.json，一键生成可直接放入课程 PPT 的 4 张高清学术对比图（300 DPI）：
1. fig1_param_efficiency.png  —— 实验 1：参数效率（参数量 vs 准确率柱状图 + 训练收敛曲线）
2. fig2a_memory_wall.png      —— 实验 2a：显存墙（O(K) 线性暴涨 vs O(1) 常数水平线）
3. fig2b_overthinking.png     —— 实验 2b：推理外推与 Overthinking（k=1..30 准确率与残差曲线）
4. fig3_deq_compute_cost.png  —— 实验 3：DEQ 的计算代价（Anderson vs Picard + 单 epoch 耗时 + 刚性增长曲线）
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "explicit_1": "#7F8C8D",  # 中性灰：1 层显式基线
    "explicit_k": "#2E86AB",  # 深海蓝：5 层显式网络（5x 参数）
    "loop_k": "#E67E22",      # 活力橙：循环网络 Loop（1x 参数，O(K) 显存）
    "deq": "#1B9E77",         # 翡翠绿：隐式平衡网络 DEQ（1x 参数，O(1) 显存）
    "deq_bwd": "#D95F02",     # 反向迭代曲线色
    "picard": "#C0392B",      # 朴素迭代对比色
}


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


def plot_fig1_param_efficiency(data: dict, out_dir: Path):
    m = data["exp1_models"]
    k_steps = data["config"]["k_steps"]
    keys = ["explicit_1", "loop_k", "deq", "explicit_k"]
    labels = [
        "Explicit\n(1-Layer)",
        f"Loop\n(K={k_steps}, Shared)",
        "DEQ\n(Implicit, K->inf)",
        f"Explicit\n({k_steps}-Layer)",
    ]
    colors = [PALETTE[k] for k in keys]
    best_accs = [m[k]["best_test_acc"] for k in keys]
    core_params_k = [m[k]["params"]["core"] / 1e3 for k in keys]
    total_params_k = [m[k]["params"]["total"] / 1e3 for k in keys]
    base_core = m["explicit_1"]["params"]["core"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.08, 1.15]})

    # 左图：参数效率对比柱状图
    x = np.arange(len(keys))
    bars = ax1.bar(x, best_accs, width=0.56, color=colors, edgecolor="#2C3E50", linewidth=1.0, zorder=3)
    ymin = max(55.0, min(best_accs) - 8.0)
    ymax = min(100.0, max(best_accs) + 5.5)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Best CIFAR-10 Test Accuracy (%)")
    ax1.set_title("Exp 1a: Parameter Efficiency (Same ResNetLayer)")

    for bar, acc, cp, k_name in zip(bars, best_accs, core_params_k, keys):
        ratio = m[k_name]["params"]["core"] / base_core
        delta = acc - best_accs[0]
        delta_str = f" (+{delta:.1f}%)" if k_name != "explicit_1" else ""
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            acc + 0.4,
            f"{acc:.2f}%{delta_str}\n({ratio:.0f}x Core: {cp:.1f}K)",
            ha="center",
            va="bottom",
            fontsize=8.7,
            fontweight="bold",
            color="#1F2937",
        )

    # 右图：测试准确率随 Epoch 演化曲线
    epochs = np.arange(1, len(m["explicit_1"]["test_acc"]) + 1)
    curve_specs = [
        ("explicit_1", f"Explicit 1-Layer (1x Core, {total_params_k[0]:.1f}K)", "--", "o"),
        ("loop_k", f"Loop K={k_steps} (1x Core, {total_params_k[1]:.1f}K)", "-", "s"),
        ("deq", f"DEQ Implicit (1x Core, {total_params_k[2]:.1f}K)", "-", "^"),
        ("explicit_k", f"Explicit {k_steps}-Layer (5x Core, {total_params_k[3]:.1f}K)", "-.", "D"),
    ]
    for k_name, leg, ls, mk in curve_specs:
        ax2.plot(
            epochs,
            m[k_name]["test_acc"],
            label=leg,
            color=PALETTE[k_name],
            linestyle=ls,
            marker=mk,
            markersize=4.8,
            linewidth=2.1,
        )

    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Exp 1b: Test Accuracy Trajectory on CIFAR-10")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93)

    fig.tight_layout(pad=1.5)
    save_path = out_dir / "fig1_param_efficiency.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_fig2a_memory_wall(data: dict, out_dir: Path):
    mem = data["exp2a_memory"]
    depths = mem["depths"]
    exp_mb = mem["explicit_mb"]
    loop_mb = mem["loop_mb"]
    deq_mb = mem["deq_mb"]

    fig, ax = plt.subplots(figsize=(7.8, 4.8))

    ax.plot(
        depths, exp_mb, label="Explicit Network (K Independent Layers) — O(K)",
        color=PALETTE["explicit_k"], marker="D", markersize=6.5, linewidth=2.4, linestyle="-."
    )
    ax.plot(
        depths, loop_mb, label="Loop Model (Shared Weights, BPTT) — O(K)",
        color=PALETTE["loop_k"], marker="s", markersize=6.5, linewidth=2.4, linestyle="-"
    )
    ax.plot(
        depths, deq_mb, label="DEQ (Implicit Differentiation) — O(1)",
        color=PALETTE["deq"], marker="^", markersize=7.0, linewidth=2.8, linestyle="-"
    )

    ax.fill_between(depths, deq_mb, loop_mb, color=PALETTE["loop_k"], alpha=0.10, label="Activation Memory Saved by DEQ")

    ratio = loop_mb[-1] / max(deq_mb[-1], 1e-3)
    ax.annotate(
        f"K={depths[-1]}: {loop_mb[-1]:.0f} MB vs {deq_mb[-1]:.0f} MB\n({ratio:.1f}x Less Memory!)",
        xy=(depths[-1], deq_mb[-1]),
        xytext=(depths[-1] - 18, (loop_mb[-1] + deq_mb[-1]) * 0.48),
        arrowprops=dict(arrowstyle="->", color="#1F2937", lw=1.4),
        fontsize=9.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=PALETTE["deq"], lw=1.2),
    )

    ax.set_xlabel("Effective Depth / Solver Iterations K")
    ax.set_ylabel(f"Peak Forward+Backward Memory (MB, batch={mem['batch_size']})")
    ax.set_title("Exp 2a: The Training Memory Wall — O(K) BPTT vs. O(1) Implicit DEQ")
    ax.set_xticks(depths)
    ax.set_ylim(0, max(max(exp_mb), max(loop_mb)) * 1.15)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout()
    save_path = out_dir / "fig2a_memory_wall.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_fig2b_overthinking(data: dict, out_dir: Path):
    ot = data["exp2b_overthinking"]
    steps = np.array(ot["steps"])
    k_train = ot["k_train"]
    loop_acc = np.array(ot["loop_acc"])
    deq_acc = np.array(ot["deq_acc"])
    loop_res = np.array(ot["loop_residual"])
    deq_res = np.array(ot["deq_residual"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # 左图：测试准确率 vs 测试迭代步数 k
    ax1.axvspan(k_train, steps[-1], color="#FEF3C7", alpha=0.45, label=f"Extrapolation Zone (k > K_train={k_train})")
    ax1.axvline(k_train, color="#B45309", linestyle="--", linewidth=1.5)
    ax1.plot(steps, loop_acc, color=PALETTE["loop_k"], linewidth=2.4, marker="o", markersize=4.2,
             label=f"Loop Model (Trained at K={k_train})")
    ax1.plot(steps, deq_acc, color=PALETTE["deq"], linewidth=2.5, marker="^", markersize=4.4,
             label="DEQ (Trained via Fixed-Point)")

    ax1.scatter([k_train], [loop_acc[k_train - 1]], color="#B45309", s=75, zorder=5)
    drop = loop_acc[k_train - 1] - loop_acc[-1]
    ax1.annotate(
        f"Loop peaks at k={k_train}: {loop_acc[k_train-1]:.1f}%\nDrops to {loop_acc[-1]:.1f}% at k={steps[-1]} ({-drop:+.1f}%)",
        xy=(k_train, loop_acc[k_train - 1]),
        xytext=(k_train + 4.5, max(min(loop_acc[k_train:]) - 16.0, 26.0)),
        arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.3),
        fontsize=8.9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFBEB", edgecolor="#D97706"),
    )

    ax1.annotate(
        f"DEQ converges & stays flat\n({deq_acc[-1]:.1f}% at k={steps[-1]})",
        xy=(22, deq_acc[21]),
        xytext=(15.5, min(deq_acc[-1] + 5.0, 92.0)),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
        fontsize=8.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ECFDF5", edgecolor=PALETTE["deq"]),
    )

    ax1.set_ylim(max(0, min(loop_acc.min(), deq_acc.min()) - 6), min(100, max(loop_acc.max(), deq_acc.max()) + 12))
    ax1.set_xlabel("Test-Time Iteration Steps k")
    ax1.set_ylabel("CIFAR-10 Test Accuracy (%)")
    ax1.set_title("Exp 2b-1: Test Accuracy Extrapolation (k = 1..30)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # 右图：步间相对残差 ||f(z_k) - z_k|| / ||f(z_k)||（对数坐标）
    ax2.axvspan(k_train, steps[-1], color="#FEF3C7", alpha=0.45)
    ax2.axvline(k_train, color="#B45309", linestyle="--", linewidth=1.5, label=f"Trained Horizon K={k_train}")
    ax2.semilogy(steps, loop_res, color=PALETTE["loop_k"], linewidth=2.4, marker="o", markersize=4.2,
                 label="Loop Residual ||z_{k+1} - z_k|| / ||z_{k+1}||")
    ax2.semilogy(steps, deq_res, color=PALETTE["deq"], linewidth=2.5, marker="^", markersize=4.4,
                 label="DEQ Residual ||f(z_k) - z_k|| / ||f(z_k)||")

    ratio_res = loop_res[-1] / max(deq_res[-1], 1e-12)
    ax2.annotate(
        f"At k={steps[-1]}:\nDEQ is {ratio_res:.1f}x closer\nto equilibrium!",
        xy=(steps[-1], deq_res[-1]),
        xytext=(steps[-1] - 12, deq_res[-1] * 2.2),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
        fontsize=8.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=PALETTE["deq"]),
    )

    ax2.set_xlabel("Test-Time Iteration Steps k")
    ax2.set_ylabel("Relative Fixed-Point Residual (log scale)")
    ax2.set_title("Exp 2b-2: Equilibrium Convergence vs. Non-Equilibrium Drift")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=1.5)
    save_path = out_dir / "fig2b_overthinking.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_fig3_compute_cost(data: dict, out_dir: Path):
    sol = data["exp3a_solvers"]
    stage = sol.get("trained_stage", sol["init_stage"])
    picard_res = stage["picard_res"]
    anderson_res = stage["anderson_res"]

    m = data["exp1_models"]
    deq_hist = m["deq"]
    k_steps = data["config"]["k_steps"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # 3a：普通不动点迭代 vs Anderson 加速（在训练后真实 DEQ 层上）
    iters_p = np.arange(1, len(picard_res) + 1)
    iters_a = np.arange(1, len(anderson_res) + 1)
    ax1.semilogy(iters_p, picard_res, color=PALETTE["picard"], linewidth=2.3, linestyle="--", marker="o",
                 markersize=3.6, label="Naive Picard Iteration")
    ax1.semilogy(iters_a, anderson_res, color=PALETTE["deq"], linewidth=2.5, marker="^",
                 markersize=4.0, label="Anderson Acceleration (m=5)")
    ax1.axhline(data["config"]["deq_tol"], color="#4B5563", linestyle=":", linewidth=1.3,
                label=f"Target tol = {data['config']['deq_tol']:.0e}")
    ax1.set_xlabel("Solver Iteration")
    ax1.set_ylabel("Relative Residual (log scale)")
    ax1.set_title("Exp 3a: Picard vs. Anderson Solver")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # 3b-1：各模型单 Epoch 平均纯训练耗时对比
    keys = ["explicit_1", "explicit_k", "loop_k", "deq"]
    names = [
        "Explicit\n1-Layer",
        f"Explicit\n{k_steps}-Layer",
        f"Loop\nK={k_steps}",
        "DEQ\n(Implicit)",
    ]
    times = [m[k]["avg_epoch_time_sec"] for k in keys]
    colors = [PALETTE[k] for k in keys]

    x = np.arange(len(keys))
    bars = ax2.bar(x, times, width=0.55, color=colors, edgecolor="#2C3E50", linewidth=1.0, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Avg Training Time per Epoch (s)")
    ax2.set_title("Exp 3b-1: Compute Cost (Time-for-Memory)")
    ax2.set_ylim(0, max(times) * 1.24)

    loop_t = m["loop_k"]["avg_epoch_time_sec"]
    for bar, t, k_name in zip(bars, times, keys):
        tag = f"{t:.2f}s" if k_name != "deq" else f"{t:.1f}s\n({t / max(loop_t, 1e-3):.1f}x Loop)"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            t + max(times) * 0.025,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold",
        )

    # 3b-2：DEQ 训练过程中的刚性增长（平均前/反向迭代步数随 Epoch 攀升）
    epochs = np.arange(1, len(deq_hist["deq_fwd_iters"]) + 1)
    max_it = data["config"]["deq_max_iter"]
    ax3.plot(epochs, deq_hist["deq_fwd_iters"], color=PALETTE["deq"], marker="^", markersize=5.2,
             linewidth=2.4, label="Forward Anderson Iters")
    ax3.plot(epochs, deq_hist["deq_bwd_iters"], color=PALETTE["deq_bwd"], marker="s", markersize=4.8,
             linewidth=2.3, linestyle="--", label="Backward Anderson Iters")
    ax3.axhline(max_it, color="#6B7280", linestyle=":", linewidth=1.3, label=f"Solver Cap (max_iter={max_it})")
    ax3.set_ylim(0, max_it + 4)
    ax3.set_xlabel("Training Epoch")
    ax3.set_ylabel(f"Avg Solver Iters (tol={data['config']['deq_tol']:.0e})")
    ax3.set_title("Exp 3b-2: Growing Stiffness Over Training")
    ax3.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=1.4)
    save_path = out_dir / "fig3_deq_compute_cost.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot PPT-ready figures for Tiny Loop experiments")
    parser.add_argument("--results", type=str, default="outputs/results.json", help="Path to results.json")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    res_path = here / args.results if not Path(args.results).is_absolute() else Path(args.results)
    out_dir = res_path.parent

    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    setup_style()
    plot_fig1_param_efficiency(data, out_dir)
    plot_fig2a_memory_wall(data, out_dir)
    plot_fig2b_overthinking(data, out_dir)
    plot_fig3_compute_cost(data, out_dir)
    print("\nAll 4 PPT figures generated successfully!")


if __name__ == "__main__":
    main()
