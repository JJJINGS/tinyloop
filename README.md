# Tiny Loop：三种深度范式的极简控制变量实验（Explicit vs. Loop vs. DEQ）

本项目面向 **15 分钟数学/深度学习课程汇报**，拿掉复杂工程外壳，严格使用**完全相同的单块 `ResNetLayer`、输入映射层（Stem）与分类头（Head）**，在 CIFAR-10 上通过 **3 组控制变量实验 + 4 张高清学术图（300 DPI）**，完整闭环呈现“为什么需要 Loop → Loop 踩了什么坑 → DEQ 怎么救场 → DEQ 又付出了什么代价”。

---

## 一、代码库结构

```text
tiny_loop/
├── models.py            # 核心代码：共享 ResNetLayer + Picard/Anderson 求解器 + Explicit / Loop / DEQ 三种网络
├── data.py              # CIFAR-10 高速显存预加载（复用本地数据集，消除 CPU IO 瓶颈）
├── run_experiments.py   # 一键运行全部 3 组控制变量实验，保存指标到 outputs/results.json 与权重
├── plot_results.py      # 读取 results.json，生成 4 张可直接放进 PPT 的 300 DPI 高清对比图
├── run_all.sh           # 一键实验 + 出图启动脚本（默认运行于空闲卡 npu:1）
└── outputs/
    ├── train.log                     # 完整实测日志
    ├── results.json                  # 所有实验指标原始数据
    ├── checkpoints/                  # 训练好的 4 个模型权重（explicit_1 / explicit_5 / loop_5 / deq）
    ├── fig1_param_efficiency.png     # 图 1：参数效率对比（参数量 vs 准确率 + 收敛曲线）
    ├── fig2a_memory_wall.png         # 图 2a：训练显存墙（O(K) 斜直线 vs O(1) 水平线）
    ├── fig2b_overthinking.png        # 图 2b：测试外推 k=1..30（Loop 的 Overthinking vs DEQ 不动点收敛）
    └── fig3_deq_compute_cost.png     # 图 3：DEQ 计算代价（Anderson 加速 + 单 epoch 耗时 + 刚性增长）
```

---

## 二、实测结果总览（可直接抄进 PPT 总结页）

所有模型严格使用同一核心块 `ResNetLayer(chan=32, inner_chan=64)`，在 CIFAR-10 上训练 15 Epoch（`AdamW`, `lr=1.5e-3`, `batch_size=512`）：

| 维度 | Explicit (1-Layer) | Explicit (5-Layer) | Loop (K=5, Shared) | DEQ (Implicit, $K\to\infty$) |
| :--- | :---: | :---: | :---: | :---: |
| **核心块参数量** | `37.1K` ($1\times$) | `185.6K` ($5\times$) | **`37.1K` ($1\times$)** | **`37.1K` ($1\times$)** |
| **总参数量** | `43.3K` | `191.8K` | **`43.3K`** | **`43.3K`** |
| **最佳测试准确率** | `74.83%` | `81.22%` (+6.4%) | **`78.51%` (+3.7%)** | **`78.18%` (+3.4%)** |
| **$K=40$ 峰值训练显存** | `4008.6 MB` ($O(K)$) | `4008.6 MB` ($O(K)$) | `4003.0 MB` ($O(K)$) | **`737.8 MB` ($O(1)$，省 5.4x)** |
| **外推至 $k=30$ 准确率** | 无法外推 | 无法外推 | `64.81%` (**暴跌 -13.7%**) | **`78.13%` (稳如直线)** |
| **外推至 $k=30$ 相对残差** | — | — | `1.55e-1`（不收敛） | **`2.52e-2`（低 6.1x）** |
| **稳态单 Epoch 耗时** | **`1.22 s`** | `3.62 s` | `3.62 s` | `70.2 s` (**慢 19.4x，且越训越慢**) |

---

## 三、4 张高清图表与 PPT 讲解要点

| 图表文件 | 对应实验 | PPT 一句话结论 |
| :--- | :--- | :--- |
| `outputs/fig1_param_efficiency.png` | **实验 1：参数效率** | 同样只用 **1/5 核心参数（37.1K vs 185.6K）**，`Loop (78.51%)` 和 `DEQ (78.18%)` 双双大幅超越 `1-Layer Explicit (74.83%)`，逼近 `5-Layer Explicit (81.22%)`。 |
| `outputs/fig2a_memory_wall.png` | **实验 2a：显存墙** | 虽然 Loop 共享了参数，但 BPTT 必须缓存每一步激活值，深度 $K$ 从 2 扫到 40 时显存与 Explicit 一样呈 **$O(K)$ 线性暴涨至 ~4.0 GB**；而 DEQ 依靠隐函数定理将显存钉死在 **`738 MB` 的 $O(1)$ 水平线**（$K=40$ 时省 **5.4 倍**）。 |
| `outputs/fig2b_overthinking.png` | **实验 2b：过度思考** | 测试时拉长迭代至 $k=1 \dots 30$：`Loop` 在训练步数 $k=5$ 达峰（`78.5%`）后外推即崩塌跌至 `64.8%`（`-13.7%`），残差卡在 `0.155`；`DEQ` 随步数单调收敛到 `78.1%` 后稳如水平线，残差持续压低至 `0.025`（比 Loop 低 **6.1 倍**）。 |
| `outputs/fig3_deq_compute_cost.png` | **实验 3：计算代价** | ① Anderson 加速残差比朴素 Picard 低 **5 倍以上**；② **时间换显存**：DEQ 平均耗时 `70.2s/epoch`（比 Loop 慢 **19.4 倍**）；③ **刚性增长**：随着权重增长 $\rho(J_f)\to 1$，DEQ 前向求根步数从第 1 轮的 **`10.4` 步**一路攀升至第 8 轮触顶 **`25` 步上限**（单轮耗时从 `35.9s` 涨到 `74.3s`），直观揭示“越训越慢”的硬伤。 |

---

## 四、一键复现与秒级重绘命令

### 1. 一键运行全部实验 + 出图（默认使用空闲卡 `npu:1`）
```bash
bash /home/ma-user/modelarts/user-job-dir/yzh/code/tiny_loop/run_all.sh
```

### 2. 仅调整图表样式并 1 秒重绘（无需重训模型）
```bash
cd /home/ma-user/modelarts/user-job-dir/yzh/code/tiny_loop
/home/ma-user/modelarts/user-job-dir/yzh/envs/deq/bin/python plot_results.py --results outputs/results.json
```
