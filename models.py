"""
tiny_loop/models.py
三种深度范式的严格控制变量实现：
1. ExplicitNet : K 个独立参数的 ResNetLayer 串联
2. LoopNet     : 1 个共享参数的 ResNetLayer 循环迭代 K 步（BPTT 反传）
3. DEQNet      : 1 个共享参数的 ResNetLayer 求解不动点 z* = f(z*, x)（隐函数定理 O(1) 显存反传）

所有模型共享完全相同的输入映射层（Stem）、核心块结构（ResNetLayer）与分类头（Head）。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


# ============================================================================
# 1. 核心共享残差块（三种范式严格复用完全相同的结构与参数量）
# ============================================================================

class ResNetLayer(nn.Module):
    """
    输入注入式残差卷积块 z_{k+1} = f_theta(z_k, x)。
    采用温和的阻尼与残差缩放（0.5*z + norm2(x) + 0.25*conv2(y)），保证：
    - 训练初期局部谱半径 rho(J_f) < 1，DEQ 前反向求解器能快速收敛（~10 步）；
    - 训练中后期随权重增长，谱半径逐渐逼近 1，自然呈现出 DEQ 经典的“刚性增长（越训越慢）”现象；
    - 三种模型（Explicit / Loop / DEQ）100% 共享完全相同的此层定义，严格控制变量。
    """

    def __init__(self, n_channels: int, n_inner_channels: int, kernel_size: int = 3, num_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(n_channels, n_inner_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.conv2 = nn.Conv2d(n_inner_channels, n_channels, kernel_size, padding=kernel_size // 2, bias=False)
        self.norm1 = nn.GroupNorm(num_groups, n_inner_channels)
        self.norm2 = nn.GroupNorm(num_groups, n_channels)
        self.norm3 = nn.GroupNorm(num_groups, n_channels)
        with torch.no_grad():
            self.conv1.weight.normal_(0, 0.01)
            self.conv2.weight.normal_(0, 0.01)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(F.relu(self.conv1(z)))
        return self.norm3(F.relu(0.5 * z + self.norm2(x) + 0.25 * self.conv2(y)))


# ============================================================================
# 2. 不动点求解器：朴素前向迭代（Picard）与 Anderson 加速
# ============================================================================

def _rel_residual(fx: torch.Tensor, x: torch.Tensor) -> float:
    """计算相对残差 ||f(z) - z|| / (||f(z)|| + 1e-5)（单次 host sync）"""
    return ((fx - x).norm() / (1e-5 + fx.norm())).item()


def forward_iteration(f, x0: torch.Tensor, max_iter: int = 50, tol: float = 1e-2, return_traj: bool = False):
    """朴素不动点迭代（Picard Iteration）：z_{k+1} = f(z_k)"""
    z = x0
    res = []
    traj = []
    for _ in range(max_iter):
        fz = f(z)
        res.append(_rel_residual(fz, z))
        z = fz
        if return_traj:
            traj.append(z.clone())
        if tol > 0 and res[-1] < tol:
            break
    if return_traj:
        return z, res, traj
    return z, res


def anderson(
    f,
    x0: torch.Tensor,
    m: int = 5,
    lam: float = 1e-4,
    max_iter: int = 25,
    tol: float = 1e-2,
    beta: float = 1.0,
    return_traj: bool = False,
):
    """
    Anderson 加速不动点求解器。
    - 支持任意 max_iter >= 1，并记录每一步相对残差 ||f(z_k) - z_k|| / ||f(z_k)||。
    - return_traj=True 时对每步输出执行 .clone()，避免被 m 槽环形缓冲区后续覆盖。
    """
    bsz = x0.shape[0]
    flat_dim = x0[0].numel()
    X = torch.zeros(bsz, m, flat_dim, dtype=x0.dtype, device=x0.device)
    F_hist = torch.zeros(bsz, m, flat_dim, dtype=x0.dtype, device=x0.device)

    res = []
    traj = []

    # Step 0 (第 1 次评估 f)
    X[:, 0] = x0.reshape(bsz, -1)
    F_hist[:, 0] = f(x0).reshape(bsz, -1)
    res.append(_rel_residual(F_hist[:, 0], X[:, 0]))
    if return_traj:
        traj.append(F_hist[:, 0].view_as(x0).clone())
    if max_iter == 1 or (tol > 0 and res[-1] < tol):
        out = F_hist[:, 0].view_as(x0)
        return (out, res, traj) if return_traj else (out, res)

    # Step 1 (第 2 次评估 f)
    X[:, 1] = F_hist[:, 0]
    F_hist[:, 1] = f(X[:, 1].view_as(x0)).reshape(bsz, -1)
    res.append(_rel_residual(F_hist[:, 1], X[:, 1]))
    if return_traj:
        traj.append(F_hist[:, 1].view_as(x0).clone())
    if max_iter == 2 or (tol > 0 and res[-1] < tol):
        out = F_hist[:, 1].view_as(x0)
        return (out, res, traj) if return_traj else (out, res)

    H_mat = torch.zeros(bsz, m + 1, m + 1, dtype=x0.dtype, device=x0.device)
    H_mat[:, 0, 1:] = H_mat[:, 1:, 0] = 1.0
    y = torch.zeros(bsz, m + 1, 1, dtype=x0.dtype, device=x0.device)
    y[:, 0] = 1.0
    eye_m = torch.eye(m, dtype=x0.dtype, device=x0.device)[None]

    k = 1
    for k in range(2, max_iter):
        n = min(k, m)
        G = F_hist[:, :n] - X[:, :n]
        H_mat[:, 1 : n + 1, 1 : n + 1] = torch.bmm(G, G.transpose(1, 2)) + lam * eye_m[:, :n, :n]
        if H_mat.device.type == "npu":
            alpha = torch.linalg.solve(
                H_mat[:, : n + 1, : n + 1].cpu(), y[:, : n + 1].cpu()
            )[:, 1 : n + 1, 0].to(x0.device)
        else:
            alpha = torch.linalg.solve(H_mat[:, : n + 1, : n + 1], y[:, : n + 1])[:, 1 : n + 1, 0]

        slot = k % m
        X[:, slot] = beta * (alpha[:, None] @ F_hist[:, :n])[:, 0] + (1.0 - beta) * (alpha[:, None] @ X[:, :n])[:, 0]
        F_hist[:, slot] = f(X[:, slot].view_as(x0)).reshape(bsz, -1)

        res.append(_rel_residual(F_hist[:, slot], X[:, slot]))
        if return_traj:
            traj.append(F_hist[:, slot].view_as(x0).clone())
        if tol > 0 and res[-1] < tol:
            break

    out = X[:, k % m].view_as(x0)
    return (out, res, traj) if return_traj else (out, res)


# ============================================================================
# 3. DEQ 隐式不动点层（前向 no_grad 求根 + 反向隐函数定理 O(1) 显存）
# ============================================================================

class DEQFixedPoint(nn.Module):
    def __init__(self, f: nn.Module, solver=anderson, **kwargs):
        super().__init__()
        self.f = f
        self.solver = solver
        self.kwargs = kwargs
        self.forward_res = []
        self.backward_res = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 前向关掉计算图，用 Anderson 求解不动点 z* = f(z*, x) -> O(1) 显存
        with torch.no_grad():
            z, self.forward_res = self.solver(
                lambda z_var: self.f(z_var, x), torch.zeros_like(x), **self.kwargs
            )

        # 2. 在不动点处仅挂载“单步”计算图
        z = self.f(z, x)

        # 3. 反向通过隐函数定理解线性方程 (I - J_f^T) g = grad
        #    因为方程对右端项严格线性，求解前按样本缩放到与前向同量级，防止大 batch 下小梯度被 lam 淹没
        if z.requires_grad:
            z0 = z.clone().detach().requires_grad_()
            f0 = self.f(z0, x)

            def backward_hook(grad):
                bsz = grad.shape[0]
                flat_dim = grad[0].numel()
                scale = (
                    grad.reshape(bsz, -1).norm(dim=1).clamp(min=1e-12).view(bsz, 1, 1, 1)
                    / math.sqrt(flat_dim)
                )
                g_in = grad / scale
                g_out, self.backward_res = self.solver(
                    lambda y: autograd.grad(f0, z0, y, retain_graph=True)[0] + g_in,
                    g_in,
                    **self.kwargs,
                )
                return g_out * scale

            z.register_hook(backward_hook)
        return z


# ============================================================================
# 4. 三种深度范式的统一分类网络封装（控制变量：相同 Stem 与 Head）
# ============================================================================

class BaseVisionBackbone(nn.Module):
    """共享的输入映射层（Stem）与分类头（Head），严格贴合原教程结构"""

    def __init__(self, chan: int = 32, num_classes: int = 10):
        super().__init__()
        self.chan = chan
        self.stem = nn.Sequential(
            nn.Conv2d(3, chan, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(chan),
        )
        self.head = nn.Sequential(
            nn.BatchNorm2d(chan),
            nn.AvgPool2d(8, 8),
            nn.Flatten(),
            nn.Linear(chan * 4 * 4, num_classes),
        )


class ExplicitNet(BaseVisionBackbone):
    """范式 1：传统显式深度网络 —— K 个独立参数的 ResNetLayer 堆叠"""

    def __init__(self, chan: int = 32, inner_chan: int = 64, num_layers: int = 5, num_groups: int = 8):
        super().__init__(chan=chan)
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            [ResNetLayer(chan, inner_chan, num_groups=num_groups) for _ in range(num_layers)]
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.stem(img)
        # 1 层显式网络以 z0=x 启动，确保其 conv1/conv2 全部有效参与计算；多层则统一从 z0=0 迭代推进
        z = x if self.num_layers == 1 else torch.zeros_like(x)
        for layer in self.layers:
            z = layer(z, x)
        return self.head(z)


class LoopNet(BaseVisionBackbone):
    """范式 2：循环模型（Loop Model）—— 1 个共享 ResNetLayer 循环跑 K 步"""

    def __init__(self, chan: int = 32, inner_chan: int = 64, num_steps: int = 5, num_groups: int = 8):
        super().__init__(chan=chan)
        self.num_steps = num_steps
        self.layer = ResNetLayer(chan, inner_chan, num_groups=num_groups)

    def forward(self, img: torch.Tensor, steps: int = None) -> torch.Tensor:
        k_steps = self.num_steps if steps is None else steps
        x = self.stem(img)
        z = torch.zeros_like(x)
        for _ in range(k_steps):
            z = self.layer(z, x)
        return self.head(z)

    @torch.no_grad()
    def rollout_trajectory(self, img: torch.Tensor, max_steps: int = 30):
        """测试阶段拉长迭代 k = 1..max_steps，返回每一步的分类 logits 和相对残差"""
        self.eval()
        x = self.stem(img)
        z = torch.zeros_like(x)
        logits_list, residuals = [], []
        for _ in range(max_steps):
            z_next = self.layer(z, x)
            residuals.append(_rel_residual(z_next, z))
            z = z_next
            logits_list.append(self.head(z))
        return logits_list, residuals


class DEQNet(BaseVisionBackbone):
    """范式 3：隐式深度平衡网络（DEQ）—— 1 个共享 ResNetLayer 直接求不动点 z* = f(z*, x)"""

    def __init__(
        self,
        chan: int = 32,
        inner_chan: int = 64,
        num_groups: int = 8,
        max_iter: int = 25,
        tol: float = 1e-2,
        m: int = 5,
    ):
        super().__init__(chan=chan)
        self.layer = ResNetLayer(chan, inner_chan, num_groups=num_groups)
        self.deq = DEQFixedPoint(self.layer, solver=anderson, max_iter=max_iter, tol=tol, m=m)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.stem(img)
        z = self.deq(x)
        return self.head(z)

    @torch.no_grad()
    def rollout_trajectory(self, img: torch.Tensor, max_steps: int = 30, use_anderson: bool = True):
        """测试阶段跟踪 k = 1..max_steps 的求解轨迹，返回每一步的 logits 和相对残差"""
        self.eval()
        x = self.stem(img)
        if use_anderson:
            _, residuals, traj = anderson(
                lambda z_var: self.layer(z_var, x),
                torch.zeros_like(x),
                m=self.deq.kwargs.get("m", 5),
                max_iter=max_steps,
                tol=0.0,  # 强制跑满 max_steps 以便绘制完整外推曲线
                return_traj=True,
            )
        else:
            _, residuals, traj = forward_iteration(
                lambda z_var: self.layer(z_var, x),
                torch.zeros_like(x),
                max_iter=max_steps,
                tol=0.0,
                return_traj=True,
            )
        logits_list = [self.head(z_k) for z_k in traj]
        return logits_list, residuals


def count_parameters(model: nn.Module) -> dict:
    """统计总参数量与核心残差层（Core）参数量"""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stem_head = sum(p.numel() for p in model.stem.parameters()) + sum(p.numel() for p in model.head.parameters())
    return {
        "total": total,
        "core": total - stem_head,
        "stem_head": stem_head,
    }
