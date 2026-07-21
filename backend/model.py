"""
model.py
--------
Species classifier backbone. Single shared model trained across all organ
types (leaf/flower/fruit/bark) — organ is metadata, not a separate model.
Transfer learning on EfficientNet-B0 keeps this trainable on a laptop GPU
or even CPU (slowly) for a few thousand images per class.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class OrganAwareClassifier(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        in_features = backbone.classifier[1].in_features

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)  # raw logits

    def freeze_backbone(self):
        """Freeze conv layers, train only classifier head (fast fine-tune)."""
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = True


def build_model(num_classes: int, pretrained: bool = True) -> OrganAwareClassifier:
    return OrganAwareClassifier(num_classes=num_classes, pretrained=pretrained)


def get_transforms(train: bool = True):
    """ImageNet-normalized transforms, EfficientNet-B0 expects 224x224."""
    from torchvision import transforms

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])