"""
CNN Deepfake Detection Module — EfficientNet-B4 Classifier.

Uses a pretrained EfficientNet-B4 backbone (via timm) with a binary
forensic classification head for face-level deepfake detection.

EfficientNet-B4 provides significantly stronger generalization than
vanilla XceptionNet for deepfake detection tasks, with better
performance on in-the-wild faces when using ImageNet pretrained features.

Fine-tuned Weights:
    Place deepfake-specific checkpoint at:
    backend/models/efficientnet_deepfake.pth
    If not present, falls back to ImageNet-pretrained backbone (demo mode).
"""

import torch
import torch.nn as nn
import timm
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


class DeepfakeDetector:
    """
    EfficientNet-B4 based deepfake detector.

    Architecture:
        - Backbone: EfficientNet-B4 (ImageNet pretrained via timm)
        - Head: AdaptiveAvgPool → FC(1792 → 512) → ReLU → Dropout(0.3)
                → FC(512 → 128) → ReLU → Dropout(0.2) → FC(128 → 1) → Sigmoid
        - Output: Manipulation probability ∈ [0, 1]
    """

    def __init__(
        self,
        device: Optional[str] = None,
        weights_path: Optional[str] = None
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_name = "EfficientNet-B4 (Deepfake Detection)"
        self.model = self._build_model(weights_path)
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"DeepfakeDetector (EfficientNet-B4) initialized on {self.device}")

    def _build_model(self, weights_path: Optional[str] = None) -> nn.Module:
        """
        Build EfficientNet-B4 with forensic classification head.
        """
        # EfficientNet-B4: num_features = 1792
        backbone = timm.create_model("efficientnet_b4", pretrained=True, num_classes=0)

        feature_dim = backbone.num_features  # 1792

        classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        model = EfficientNetForensicNet(backbone, classifier)

        if weights_path:
            try:
                state_dict = torch.load(weights_path, map_location="cpu")
                model.load_state_dict(state_dict, strict=False)
                logger.info(f"Loaded fine-tuned deepfake weights from {weights_path}")
                self.model_name = "EfficientNet-B4 (Fine-tuned, Deepfake Detection)"
            except Exception as e:
                logger.warning(f"Could not load custom weights: {e} — using ImageNet backbone")
        else:
            logger.info("Using ImageNet-pretrained EfficientNet-B4 backbone (demo mode)")

        return model

    @torch.no_grad()
    def predict(self, face_tensor: torch.Tensor) -> float:
        """
        Predict manipulation probability for a single face tensor.

        Args:
            face_tensor: shape (3, 299, 299), normalized [-1, 1].

        Returns:
            Manipulation probability ∈ [0.0, 1.0].
        """
        if face_tensor.dim() == 3:
            face_tensor = face_tensor.unsqueeze(0)
        face_tensor = face_tensor.to(self.device)
        output = self.model(face_tensor)
        return float(output.item())

    @torch.no_grad()
    def predict_batch(self, face_tensors: List[torch.Tensor]) -> List[float]:
        """
        Predict manipulation probabilities for multiple face tensors.

        Args:
            face_tensors: List of tensors, each (3, 299, 299).

        Returns:
            List of manipulation probabilities.
        """
        if not face_tensors:
            return []
        batch = torch.stack(face_tensors).to(self.device)
        outputs = self.model(batch)
        results = outputs.squeeze(-1).tolist()
        if isinstance(results, float):
            results = [results]
        return results


class EfficientNetForensicNet(nn.Module):
    """EfficientNet-B4 backbone + binary forensic classifier."""

    def __init__(self, backbone: nn.Module, classifier: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)
