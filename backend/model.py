# """
# model.py
# --------
# Two model types live here:

# 1. OrganAwareClassifier — original softmax head. Kept for reference/
#    fallback, but needs hundreds of images per class to not overfit.

# 2. EmbeddingBackbone — frozen DINOv2 ViT feature extractor used for
#    prototype-based (few-shot) classification. No classifier head, no
#    training loop — species are represented by the mean embedding of
#    their few available images ("prototypes"), and inference is nearest-
#    prototype by cosine similarity. build_prototypes.py and proto_infer.py
#    use this one.
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torchvision.models as models


# class OrganAwareClassifier(nn.Module):
#     def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.3):
#         super().__init__()
#         weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
#         backbone = models.efficientnet_b0(weights=weights)

#         self.features = backbone.features
#         self.avgpool = backbone.avgpool
#         in_features = backbone.classifier[1].in_features

#         self.classifier = nn.Sequential(
#             nn.Dropout(dropout),
#             nn.Linear(in_features, num_classes),
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = self.features(x)
#         x = self.avgpool(x)
#         x = torch.flatten(x, 1)
#         return self.classifier(x)

#     def freeze_backbone(self):
#         for p in self.features.parameters():
#             p.requires_grad = False

#     def unfreeze_backbone(self):
#         for p in self.features.parameters():
#             p.requires_grad = True


# def build_model(num_classes: int, pretrained: bool = True) -> OrganAwareClassifier:
#     return OrganAwareClassifier(num_classes=num_classes, pretrained=pretrained)


# class EmbeddingBackbone(nn.Module):
#     """Frozen DINOv2 ViT-B/14 feature extractor. No classifier head."""

#     def __init__(self, device: torch.device):
#         super().__init__()
#         print("[MODEL] loading DINOv2 (dinov2_vitb14) via torch.hub...")
#         self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
#         self.backbone.eval().to(device)
#         for p in self.backbone.parameters():
#             p.requires_grad = False
#         self.device = device
#         self.embed_dim = self.backbone.embed_dim  # 768 for vitb14

#     @torch.no_grad()
#     def embed(self, x: torch.Tensor) -> torch.Tensor:
#         """x: (B, 3, 224, 224) normalized batch -> (B, embed_dim) L2-normalized."""
#         x = x.to(self.device)
#         feats = self.backbone(x)
#         return F.normalize(feats, dim=-1)


# def build_embedding_backbone(device: torch.device) -> EmbeddingBackbone:
#     return EmbeddingBackbone(device)


# def get_transforms(train: bool = True):
#     """ImageNet-normalized transforms, 224x224 (works for both backbones —
#     224 is divisible by DINOv2's patch size 14)."""
#     from torchvision import transforms

#     mean = [0.485, 0.456, 0.406]
#     std = [0.229, 0.224, 0.225]

#     if train:
#         return transforms.Compose([
#             transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
#             transforms.RandomHorizontalFlip(),
#             transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
#             transforms.RandomRotation(15),
#             transforms.ToTensor(),
#             transforms.Normalize(mean, std),
#         ])
#     return transforms.Compose([
#         transforms.Resize(256),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         transforms.Normalize(mean, std),
#     ])

"""
model.py
--------
Backbone for MediOrg-inspired medicinal plant identification.

EmbeddingBackbone: frozen DINOv2 ViT feature extractor. No classifier
head, no training loop -- species are represented by per-organ prototype
embeddings (mean of a few example images), and inference is nearest-
prototype matching by cosine similarity. This is the "organ-specific
encoding" stage of a multi-organ fusion pipeline (see proto_infer.py for
the relevance/reliability fusion stage).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingBackbone(nn.Module):
    """Frozen DINOv2 ViT-B/14 feature extractor. No classifier head."""

    def __init__(self, device: torch.device):
        super().__init__()
        print("[MODEL] loading DINOv2 (dinov2_vitb14) via torch.hub...")
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        self.backbone.eval().to(device)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.device = device
        self.embed_dim = self.backbone.embed_dim  # 768 for vitb14

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, 224, 224) normalized batch -> (B, embed_dim) L2-normalized."""
        x = x.to(self.device)
        feats = self.backbone(x)
        return F.normalize(feats, dim=-1)


def build_embedding_backbone(device: torch.device) -> EmbeddingBackbone:
    return EmbeddingBackbone(device)


def get_transforms(train: bool = True):
    """ImageNet-normalized transforms, 224x224 (divisible by DINOv2 patch size 14)."""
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