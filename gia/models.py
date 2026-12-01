import torch.nn as nn
import torchvision


class LeNetSigmoid(nn.Module):

    def __init__(self, num_classes):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 12, 5, padding=2, stride=2), nn.Sigmoid(),
            nn.Conv2d(12, 12, 5, padding=2, stride=2), nn.Sigmoid(),
            nn.Conv2d(12, 12, 5, padding=2, stride=1), nn.Sigmoid(),
        )
        self.fc = nn.Linear(12 * 8 * 8, num_classes)
        for p in self.parameters():
            nn.init.uniform_(p, -0.5, 0.5)

    def forward(self, x):
        return self.fc(self.body(x).flatten(1))


class CNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, x):
        return self.fc(self.body(x).flatten(1))


def resnet18(num_classes):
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
