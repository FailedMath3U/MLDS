"""Neural network architectures and activation-aware initialization for EMNIST digits."""
from __future__ import annotations
import torch
from torch import nn

ACTIVATIONS = ("RELU", "sigmoid", "tanh")
_ACT_ALIASES = {
    "relu": "RELU",
    "sigmoid": "sigmoid",
    "tanh": "tanh",
}
_ACT_FACTORIES = {
    "RELU": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}


def normalize_activation(name: str) -> str:
    """Validate and canonicalize hidden-layer activation name."""
    if not isinstance(name, str):
        raise ValueError(f"Activation must be a string, got {type(name).__name__}")
    key = _ACT_ALIASES.get(name.strip().lower())
    if key is None:
        raise ValueError(f"Unsupported activation {name!r}; expected one of {ACTIVATIONS}")
    return key


def configure_device(preferred: str = "auto") -> torch.device:
    """Select compute device and disable cuDNN on Pascal (SM < 7) GPUs where cuDNN 9 lacks conv kernels."""
    if preferred == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(preferred)

    if device.type == "cuda":
        idx = 0 if device.index is None else device.index
        major, _ = torch.cuda.get_device_capability(idx)
        if major < 7:
            torch.backends.cudnn.enabled = False
    return device


def init_weights_for_activation(module: nn.Module, activation: str) -> None:
    """Apply Kaiming initialization for ReLU and Xavier/Glorot initialization for sigmoid/tanh."""
    act_name = normalize_activation(activation)
    for mod in module.modules():
        if isinstance(mod, nn.Conv2d):
            if act_name == "RELU":
                nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
            else:
                nn.init.xavier_normal_(mod.weight, gain=nn.init.calculate_gain(act_name.lower()))
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Linear):
            if act_name == "RELU":
                nn.init.kaiming_normal_(mod.weight, mode="fan_in", nonlinearity="relu")
            else:
                nn.init.xavier_normal_(mod.weight, gain=nn.init.calculate_gain(act_name.lower()))
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.BatchNorm2d):
            if mod.weight is not None:
                nn.init.ones_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)


class DigitResCNN(nn.Module):
    """Compact 3-stage CNN with BatchNorm, residual block, and activation-aware initialization."""

    def __init__(self, activation: str, num_classes: int = 10, dropout: float = 0.2):
        super().__init__()
        act_name = normalize_activation(activation)
        act_cls = _ACT_FACTORIES[act_name]

        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            act_cls(),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            act_cls(),
            nn.MaxPool2d(2),
        )
        self.res_conv1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            act_cls(),
        )
        self.res_conv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
        )
        self.res_act = act_cls()
        self.res_pool = nn.MaxPool2d(2)
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            act_cls(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(float(dropout)),
            nn.Linear(128, num_classes),
        )
        init_weights_for_activation(self, act_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        h = self.block1(self.stem(x))
        h = self.res_pool(self.res_act(self.res_conv2(self.res_conv1(h)) + h))
        return self.head(self.block3(h))


class DigitMLP(nn.Module):
    """Two-hidden-layer MLP (784 -> 256 -> 128 -> 10) retained for baseline comparison."""

    def __init__(self, activation: str, num_classes: int = 10):
        super().__init__()
        act_name = normalize_activation(activation)
        act_cls = _ACT_FACTORIES[act_name]
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            act_cls(),
            nn.Linear(256, 128),
            act_cls(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(
    activation: str,
    arch: str = "cnn",
    seed: int = 1668,
    num_classes: int = 10,
    dropout: float = 0.2,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Build a deterministically initialized model on CPU before moving to target device."""
    act_name = normalize_activation(activation)
    arch_name = arch.strip().lower()
    if arch_name not in {"mlp", "cnn"}:
        raise ValueError(f"Unknown architecture {arch!r}; expected 'mlp' or 'cnn'")
    torch.manual_seed(int(seed))
    if arch_name == "cnn":
        model: nn.Module = DigitResCNN(act_name, num_classes=num_classes, dropout=dropout)
    else:
        model = DigitMLP(act_name, num_classes=num_classes)
    return model.to(device)
