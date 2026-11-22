"""Modelos: LeNet-sigmoide (DLG), CNN pequena (SBSeg) e ResNet-18 com GroupNorm."""
import torch.nn as nn
import torchvision


class LeNetSigmoid(nn.Module):
    """LeNet do artigo do DLG (Zhu et al., 2019) para entradas 3x32x32."""

    def __init__(self, num_classes):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 12, 5, padding=2, stride=2), nn.Sigmoid(),
            nn.Conv2d(12, 12, 5, padding=2, stride=2), nn.Sigmoid(),
            nn.Conv2d(12, 12, 5, padding=2, stride=1), nn.Sigmoid(),
        )
        self.fc = nn.Linear(12 * 8 * 8, num_classes)
        # Inicialização uniforme(-0.5, 0.5) do código original do DLG:
        # sem ela os gradientes ficam pequenos demais e o DLG falha.
        for p in self.parameters():
            nn.init.uniform_(p, -0.5, 0.5)

    def forward(self, x):
        return self.fc(self.body(x).flatten(1))


class CNN(nn.Module):
    """CNN pequena: 3 convoluções + 1 camada linear."""

    def __init__(self, num_classes):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 4x4
        )
        self.fc = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, x):
        return self.fc(self.body(x).flatten(1))


def resnet18(num_classes):
    """ResNet-18 para 32x32 (conv1 3x3, sem maxpool) com GroupNorm no lugar de BatchNorm."""
    model = torchvision.models.resnet18(
        num_classes=num_classes, norm_layer=lambda c: nn.GroupNorm(32, c)
    )
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def build_model(nome, num_classes):
    if nome == "lenet_sigmoid":
        return LeNetSigmoid(num_classes)
    if nome == "cnn":
        return CNN(num_classes)
    if nome == "resnet18":
        return resnet18(num_classes)
    raise ValueError(f"arquitetura desconhecida: {nome}")
