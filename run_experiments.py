"""
tiny_loop/run_experiments.py
一键运行全部 3 组控制变量实验，并将原始指标保存到 outputs/results.json：
- 实验 2a：显存墙测试（扫描有效深度 K = 2, 5, 10, 15, 20, 30, 40 测前反向峰值显存）
- 实验 1 & 3b：严格控制变量训练 4 个模型（Explicit-1 / Explicit-5 / Loop-5 / DEQ），
               记录测试准确率、参数量、纯算力每 epoch 耗时、以及 DEQ 前/反向平均求根步数随训练增长曲线
- 实验 2b：将训练好的 Loop-5 与 DEQ 在测试集上拉长迭代 k = 1..30，对比测试准确率与步间相对残差
- 实验 3a：普通不动点迭代（Picard）vs. Anderson 加速的残差收敛曲线
"""

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

from data import get_cifar10_loaders
from models import (
    DEQNet,
    ExplicitNet,
    LoopNet,
    ResNetLayer,
    anderson,
    count_parameters,
    forward_iteration,
)


# ============================================================================
# 设备与显存统计兼容工具（同时支持昇腾 NPU / NVIDIA CUDA / CPU）
# ============================================================================

def resolve_device(preferred: str = "npu:1") -> torch.device:
    if preferred.startswith("npu") and hasattr(torch, "npu") and torch.npu.is_available():
        idx = int(preferred.split(":")[1]) if ":" in preferred else 0
        if idx < torch.npu.device_count():
            torch.npu.set_device(idx)
            return torch.device(f"npu:{idx}")
        torch.npu.set_device(0)
        return torch.device("npu:0")
    if preferred.startswith("cuda") and torch.cuda.is_available():
        idx = int(preferred.split(":")[1]) if ":" in preferred else 0
        torch.cuda.set_device(idx)
        return torch.device(f"cuda:{idx}")
    if hasattr(torch, "npu") and torch.npu.is_available():
        idx = 1 if torch.npu.device_count() > 1 else 0
        torch.npu.set_device(idx)
        return torch.device(f"npu:{idx}")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def sync_device(device: torch.device):
    if device.type == "npu":
        torch.npu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def clear_device_cache(device: torch.device):
    gc.collect()
    if device.type == "npu":
        torch.npu.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def reset_peak_memory(device: torch.device):
    if device.type == "npu":
        torch.npu.reset_peak_memory_stats(device)
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def get_allocated_mb(device: torch.device) -> float:
    if device.type == "npu":
        return torch.npu.memory_allocated(device) / (1024 ** 2)
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device) / (1024 ** 2)
    return 0.0


def get_peak_allocated_mb(device: torch.device) -> float:
    if device.type == "npu":
        return torch.npu.max_memory_allocated(device) / (1024 ** 2)
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return 0.0


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# 实验 2a：前反向峰值显存 vs. 有效深度 K（在加载数据集前的干净显存环境下测量）
# ============================================================================

def run_exp2a_memory_wall(device: torch.device, chan: int = 32, inner_chan: int = 64, batch_size: int = 128):
    print("\n" + "=" * 72)
    print("[Exp 2a] Measuring Peak Training Memory vs. Effective Depth K ...")
    print("=" * 72)

    depths = [2, 5, 10, 15, 20, 30, 40]
    results = {
        "depths": depths,
        "batch_size": batch_size,
        "explicit_mb": [],
        "loop_mb": [],
        "deq_mb": [],
        "explicit_act_mb": [],
        "loop_act_mb": [],
        "deq_act_mb": [],
    }

    warm = torch.randn(16, 3, 32, 32, device=device)
    del warm
    clear_device_cache(device)

    def measure_single(build_fn):
        clear_device_cache(device)
        sync_device(device)
        model = build_fn().to(device)
        model.train()
        x = torch.randn(batch_size, 3, 32, 32, device=device)
        y = torch.randint(0, 10, (batch_size,), device=device)
        sync_device(device)

        base_mb = get_allocated_mb(device)
        reset_peak_memory(device)

        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        sync_device(device)

        peak_total = get_peak_allocated_mb(device)
        peak_act = max(0.0, peak_total - base_mb)

        del model, x, y, out, loss
        clear_device_cache(device)
        return round(peak_total, 2), round(peak_act, 2)

    for k in depths:
        exp_tot, exp_act = measure_single(lambda: ExplicitNet(chan=chan, inner_chan=inner_chan, num_layers=k))
        loop_tot, loop_act = measure_single(lambda: LoopNet(chan=chan, inner_chan=inner_chan, num_steps=k))
        # DEQ 设 tol=0.0 强制跑满 k 步求根（前向 k 步 + 反向 k 步），严格验证 O(1) 显存
        deq_tot, deq_act = measure_single(
            lambda: DEQNet(chan=chan, inner_chan=inner_chan, max_iter=k, tol=0.0, m=5)
        )

        results["explicit_mb"].append(exp_tot)
        results["loop_mb"].append(loop_tot)
        results["deq_mb"].append(deq_tot)
        results["explicit_act_mb"].append(exp_act)
        results["loop_act_mb"].append(loop_act)
        results["deq_act_mb"].append(deq_act)

        print(
            f"  Depth K={k:2d} | Peak Total MB -> Explicit: {exp_tot:7.1f} | "
            f"Loop (BPTT): {loop_tot:7.1f} | DEQ (Implicit): {deq_tot:6.1f}"
        )

    return results


# ============================================================================
# 实验 3a：普通不动点迭代（Picard）vs. Anderson 加速
# ============================================================================

@torch.no_grad()
def run_exp3a_solver_comparison(
    device: torch.device,
    chan: int = 32,
    inner_chan: int = 64,
    trained_deq_layer: nn.Module = None,
    max_iter: int = 35,
):
    print("\n" + "=" * 72)
    print("[Exp 3a] Comparing Picard Iteration vs. Anderson Acceleration ...")
    print("=" * 72)

    set_seed(42)
    x = torch.randn(32, chan, 32, 32, device=device)

    f_init = ResNetLayer(chan, inner_chan).to(device)
    with torch.no_grad():
        f_init.conv1.weight.normal_(0, 0.02)
        f_init.conv2.weight.normal_(0, 0.02)
    f_init.eval()

    _, picard_init = forward_iteration(lambda z: f_init(z, x), torch.zeros_like(x), max_iter=max_iter, tol=0.0)
    _, anderson_init = anderson(lambda z: f_init(z, x), torch.zeros_like(x), m=5, max_iter=max_iter, tol=0.0, beta=1.0)

    out = {
        "max_iter": max_iter,
        "init_stage": {
            "picard_res": picard_init,
            "anderson_res": anderson_init,
        },
    }
    print(f"  [Init-scale weights] Step {max_iter} residual -> Picard: {picard_init[-1]:.3e} | Anderson: {anderson_init[-1]:.3e}")

    if trained_deq_layer is not None:
        trained_deq_layer.eval()
        _, picard_trained = forward_iteration(
            lambda z: trained_deq_layer(z, x), torch.zeros_like(x), max_iter=max_iter, tol=0.0
        )
        _, anderson_trained = anderson(
            lambda z: trained_deq_layer(z, x), torch.zeros_like(x), m=5, max_iter=max_iter, tol=0.0, beta=1.0
        )
        out["trained_stage"] = {
            "picard_res": picard_trained,
            "anderson_res": anderson_trained,
        }
        print(
            f"  [Trained DEQ layer] Step {max_iter} residual -> Picard: {picard_trained[-1]:.3e} | Anderson: {anderson_trained[-1]:.3e}"
        )

    return out


# ============================================================================
# 实验 1 & 3b：训练与评估主循环（严格相同超参数、数据增强与随机种子）
# ============================================================================

@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device):
    model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_n += x.size(0)
    return {
        "acc": round(100.0 * total_correct / total_n, 2),
        "loss": round(total_loss / total_n, 4),
    }


def train_one_model(
    name: str,
    model: nn.Module,
    train_loader,
    test_loader,
    device: torch.device,
    epochs: int = 15,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    is_deq: bool = False,
):
    print("\n" + "-" * 72)
    params = count_parameters(model)
    print(f"[Train] {name} | Total Params: {params['total']:,} | Core Params: {params['core']:,}")
    print("-" * 72)

    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader), eta_min=1e-5)

    history = {
        "name": name,
        "params": params,
        "train_acc": [],
        "test_acc": [],
        "train_loss": [],
        "test_loss": [],
        "epoch_time_sec": [],
        "deq_fwd_iters": [],
        "deq_bwd_iters": [],
        "deq_weight_norm": [],
    }

    best_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        sync_device(device)
        t0 = time.perf_counter()

        ep_loss, ep_correct, ep_n = 0.0, 0, 0
        fwd_iters_sum, bwd_iters_sum, n_batches = 0, 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()

            ep_loss += loss.item() * x.size(0)
            ep_correct += (logits.argmax(dim=1) == y).sum().item()
            ep_n += x.size(0)
            n_batches += 1

            if is_deq:
                fwd_iters_sum += len(model.deq.forward_res)
                bwd_iters_sum += len(model.deq.backward_res)

        sync_device(device)
        dt = time.perf_counter() - t0

        train_acc = round(100.0 * ep_correct / ep_n, 2)
        train_loss = round(ep_loss / ep_n, 4)
        val = evaluate(model, test_loader, device)
        best_acc = max(best_acc, val["acc"])

        history["train_acc"].append(train_acc)
        history["train_loss"].append(train_loss)
        history["test_acc"].append(val["acc"])
        history["test_loss"].append(val["loss"])
        history["epoch_time_sec"].append(round(dt, 2))

        extra_msg = ""
        if is_deq:
            avg_fwd = round(fwd_iters_sum / n_batches, 2)
            avg_bwd = round(bwd_iters_sum / n_batches, 2)
            w_norm = round(
                float(torch.sqrt(sum((p.detach() ** 2).sum() for p in model.layer.parameters())).item()), 3
            )
            history["deq_fwd_iters"].append(avg_fwd)
            history["deq_bwd_iters"].append(avg_bwd)
            history["deq_weight_norm"].append(w_norm)
            extra_msg = f" | FwdIters: {avg_fwd:5.2f} | BwdIters: {avg_bwd:5.2f} | ||W||: {w_norm:.2f}"

        print(
            f"  Epoch {ep:2d}/{epochs} | Train Acc: {train_acc:5.2f}% | Test Acc: {val['acc']:5.2f}% "
            f"| Time: {dt:5.2f}s{extra_msg}"
        )

    history["best_test_acc"] = best_acc
    history["final_test_acc"] = history["test_acc"][-1]
    steady_times = history["epoch_time_sec"][1:] if len(history["epoch_time_sec"]) > 1 else history["epoch_time_sec"]
    history["avg_epoch_time_sec"] = round(float(np.mean(steady_times)), 2)
    return history


# ============================================================================
# 实验 2b：外推稳定性与 Overthinking（测试步数 k = 1..30）
# ============================================================================

@torch.no_grad()
def run_exp2b_overthinking(
    loop_model: LoopNet,
    deq_model: DEQNet,
    test_loader,
    device: torch.device,
    max_steps: int = 30,
):
    print("\n" + "=" * 72)
    print(f"[Exp 2b] Evaluating Extrapolation & Overthinking for k = 1..{max_steps} ...")
    print("=" * 72)

    loop_model.eval()
    deq_model.eval()

    loop_correct = np.zeros(max_steps, dtype=np.int64)
    deq_correct = np.zeros(max_steps, dtype=np.int64)
    loop_res_sum = np.zeros(max_steps, dtype=np.float64)
    deq_res_sum = np.zeros(max_steps, dtype=np.float64)

    total_n = 0
    n_batches = 0

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        bsz = x.size(0)
        total_n += bsz
        n_batches += 1

        loop_logits_list, loop_res = loop_model.rollout_trajectory(x, max_steps=max_steps)
        deq_logits_list, deq_res = deq_model.rollout_trajectory(x, max_steps=max_steps, use_anderson=True)

        for k in range(max_steps):
            loop_correct[k] += (loop_logits_list[k].argmax(dim=1) == y).sum().item()
            deq_correct[k] += (deq_logits_list[k].argmax(dim=1) == y).sum().item()
            loop_res_sum[k] += loop_res[k]
            deq_res_sum[k] += deq_res[k]

    steps = list(range(1, max_steps + 1))
    loop_acc = [round(100.0 * c / total_n, 2) for c in loop_correct]
    deq_acc = [round(100.0 * c / total_n, 2) for c in deq_correct]
    loop_res_avg = [float(r / n_batches) for r in loop_res_sum]
    deq_res_avg = [float(r / n_batches) for r in deq_res_sum]

    k_train = loop_model.num_steps
    print(f"  Loop (trained K={k_train}):")
    print(
        f"    k=1: Acc={loop_acc[0]:.2f}% | k={k_train} (train): Acc={loop_acc[k_train-1]:.2f}% | "
        f"k={max_steps}: Acc={loop_acc[-1]:.2f}%"
    )
    print(f"    Residual at k={k_train}: {loop_res_avg[k_train-1]:.4e} | at k={max_steps}: {loop_res_avg[-1]:.4e}")
    print("  DEQ (Implicit):")
    print(
        f"    k=1: Acc={deq_acc[0]:.2f}% | k={k_train}: Acc={deq_acc[k_train-1]:.2f}% | "
        f"k={max_steps}: Acc={deq_acc[-1]:.2f}%"
    )
    print(f"    Residual at k={k_train}: {deq_res_avg[k_train-1]:.4e} | at k={max_steps}: {deq_res_avg[-1]:.4e}")

    return {
        "k_train": k_train,
        "steps": steps,
        "loop_acc": loop_acc,
        "deq_acc": deq_acc,
        "loop_residual": loop_res_avg,
        "deq_residual": deq_res_avg,
    }


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Run Tiny Loop vs. Explicit vs. DEQ Controlled Experiments")
    parser.add_argument("--device", type=str, default="npu:1", help="Target device (e.g., npu:1, cuda:0, cpu)")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs for Experiment 1 & 3b")
    parser.add_argument("--batch-size", type=int, default=512, help="Training batch size")
    parser.add_argument("--chan", type=int, default=32, help="Feature channels in shared ResNetLayer")
    parser.add_argument("--inner-chan", type=int, default=64, help="Inner channels in shared ResNetLayer")
    parser.add_argument("--k-steps", type=int, default=5, help="Depth K for Explicit-K and Loop-K")
    parser.add_argument("--deq-tol", type=float, default=1e-2, help="Stopping tolerance for DEQ Anderson solver")
    parser.add_argument("--deq-max-iter", type=int, default=25, help="Max iterations for DEQ Anderson solver")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial learning rate for AdamW")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="Weight decay for AdamW")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Directory to save JSON results & checkpoints")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    # 1. 先在干净显存状态下测实验 2a（显存墙）
    exp2a = run_exp2a_memory_wall(device=device, chan=args.chan, inner_chan=args.inner_chan, batch_size=128)

    # 2. 将本地 CIFAR-10 全量预加载到目标设备（消除 CPU IO 瓶颈）
    train_loader, test_loader, data_root = get_cifar10_loaders(batch_size=args.batch_size, device=device)
    print(f"Preloaded CIFAR-10 onto {device} from: {data_root}")

    # 3. 严格控制变量训练 4 个对比模型（实验 1 & 实验 3b）
    k = args.k_steps

    set_seed(args.seed)
    m_exp1 = ExplicitNet(chan=args.chan, inner_chan=args.inner_chan, num_layers=1)
    h_exp1 = train_one_model(
        "Explicit (1-Layer)", m_exp1, train_loader, test_loader, device, args.epochs, args.lr, args.weight_decay
    )
    torch.save(m_exp1.state_dict(), ckpt_dir / "explicit_1.pt")

    set_seed(args.seed)
    m_expk = ExplicitNet(chan=args.chan, inner_chan=args.inner_chan, num_layers=k)
    h_expk = train_one_model(
        f"Explicit ({k}-Layer)", m_expk, train_loader, test_loader, device, args.epochs, args.lr, args.weight_decay
    )
    torch.save(m_expk.state_dict(), ckpt_dir / f"explicit_{k}.pt")

    set_seed(args.seed)
    m_loop = LoopNet(chan=args.chan, inner_chan=args.inner_chan, num_steps=k)
    h_loop = train_one_model(
        f"Loop (K={k})", m_loop, train_loader, test_loader, device, args.epochs, args.lr, args.weight_decay
    )
    torch.save(m_loop.state_dict(), ckpt_dir / f"loop_{k}.pt")

    set_seed(args.seed)
    m_deq = DEQNet(
        chan=args.chan,
        inner_chan=args.inner_chan,
        max_iter=args.deq_max_iter,
        tol=args.deq_tol,
        m=5,
    )
    h_deq = train_one_model(
        "DEQ (Implicit)", m_deq, train_loader, test_loader, device, args.epochs, args.lr, args.weight_decay, is_deq=True
    )
    torch.save(m_deq.state_dict(), ckpt_dir / "deq.pt")

    # 4. 实验 2b：测试时拉长迭代 k = 1..30 观察 Overthinking vs 不动点稳定性
    exp2b = run_exp2b_overthinking(m_loop, m_deq, test_loader, device, max_steps=30)

    # 5. 实验 3a：普通不动点迭代 vs Anderson 加速（包含训练后 DEQ 层对比）
    exp3a = run_exp3a_solver_comparison(
        device=device,
        chan=args.chan,
        inner_chan=args.inner_chan,
        trained_deq_layer=m_deq.layer,
        max_iter=35,
    )

    all_results = {
        "config": vars(args),
        "device_used": str(device),
        "data_root": data_root,
        "exp1_models": {
            "explicit_1": h_exp1,
            "explicit_k": h_expk,
            "loop_k": h_loop,
            "deq": h_deq,
        },
        "exp2a_memory": exp2a,
        "exp2b_overthinking": exp2b,
        "exp3a_solvers": exp3a,
    }

    json_path = out_dir / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nAll experiments finished! Saved full metrics to: {json_path}")


if __name__ == "__main__":
    main()
