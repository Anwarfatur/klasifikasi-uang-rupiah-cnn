import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights

from src.config import MODELS_DIR


def _configure_pretrained_cache() -> None:
    cache_dir = MODELS_DIR / "pretrained_cache"
    if cache_dir.exists():
        torch.hub.set_dir(str(cache_dir / "hub"))


_configure_pretrained_cache()


class CustomWatermarkCNN(nn.Module):
    """Four-block CNN with global average pooling to limit parameter count on small datasets."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.4):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(
    arch: str,
    num_classes: int = 2,
    pretrained: bool = True,
    unfreeze_last_n: int = 5,
) -> nn.Module:
    if arch == "custom_cnn":
        return CustomWatermarkCNN(num_classes=num_classes)

    if arch == "mobilenet_v2":
        _configure_pretrained_cache()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        for param in model.features.parameters():
            param.requires_grad = False
        if unfreeze_last_n > 0:
            for layer in list(model.features.children())[-unfreeze_last_n:]:
                for param in layer.parameters():
                    param.requires_grad = True
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unsupported architecture: {arch}")


def get_target_conv_layer(model: nn.Module, arch: str) -> nn.Module:
    if arch == "custom_cnn":
        return model.block4[2]
    if arch == "mobilenet_v2":
        return model.features[-1]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
