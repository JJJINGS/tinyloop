"""
tiny_loop/data.py
CIFAR-10 快速数据加载模块：
1. 自动复用本地已下载好的 cifar-10-batches-py，避免重复下载；
2. 将整个 CIFAR-10（仅 ~585 MB fp32）预加载至目标加速卡显存并在卡上做向量化翻转增强，
   彻底消除 CPU DataLoader 瓶颈，让实验 3b 真实反映各架构的纯计算耗时差异。
"""

from pathlib import Path
import torch
from torchvision import datasets


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def resolve_cifar10_root(preferred_root: str = None) -> str:
    """自动查找本地已有的 cifar-10-batches-py 目录，若不存在则回退到默认 data 目录"""
    candidates = []
    if preferred_root:
        candidates.append(Path(preferred_root))

    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "data",
        here.parent / "implicit network",
        Path("/home/ma-user/modelarts/user-job-dir/yzh/code/implicit network"),
        Path("/home/ma-user/modelarts/user-job-dir/yzh/implicit network"),
    ])

    for p in candidates:
        if (p / "cifar-10-batches-py").exists() or (p / "cifar-10-python.tar.gz").exists():
            return str(p)

    fallback = here / "data"
    fallback.mkdir(parents=True, exist_ok=True)
    return str(fallback)


class FastTensorDataLoader:
    """全量驻留设备内存的高速批次迭代器（支持向量化随机水平翻转增强）"""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch_size: int = 512, shuffle: bool = False, augment: bool = False):
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.n = x.size(0)

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(self.n, device=self.x.device)
            x_all = self.x[perm]
            y_all = self.y[perm]
        else:
            x_all = self.x
            y_all = self.y

        for i in range(0, self.n, self.batch_size):
            xb = x_all[i : i + self.batch_size]
            yb = y_all[i : i + self.batch_size]
            if self.augment:
                flip = torch.rand(xb.size(0), 1, 1, 1, device=xb.device) < 0.5
                xb = torch.where(flip, xb.flip(-1), xb)
            yield xb, yb


def get_cifar10_loaders(batch_size: int = 512, device: torch.device = torch.device("cpu"), data_root: str = None):
    root = resolve_cifar10_root(data_root)
    already_extracted = (Path(root) / "cifar-10-batches-py").exists()

    train_raw = datasets.CIFAR10(root=root, train=True, download=not already_extracted)
    test_raw = datasets.CIFAR10(root=root, train=False, download=not already_extracted)

    mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)

    x_train = (torch.tensor(train_raw.data, device=device).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    y_train = torch.tensor(train_raw.targets, device=device, dtype=torch.long)

    x_test = (torch.tensor(test_raw.data, device=device).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    y_test = torch.tensor(test_raw.targets, device=device, dtype=torch.long)

    train_loader = FastTensorDataLoader(x_train, y_train, batch_size=batch_size, shuffle=True, augment=True)
    test_loader = FastTensorDataLoader(x_test, y_test, batch_size=batch_size, shuffle=False, augment=False)
    return train_loader, test_loader, root
