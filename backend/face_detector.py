"""
Face Detection Module — MTCNN-based face region extraction.

Uses facenet-pytorch's MTCNN implementation for robust face detection.
Returns cropped face tensors suitable for downstream deepfake classification.
"""

import torch
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
from typing import List, Tuple, Optional


class FaceDetector:
    """MTCNN-based face detector optimized for forensic analysis."""

    def __init__(self, device: Optional[str] = None, min_face_size: int = 40):
        """
        Initialize MTCNN face detector.

        Args:
            device: 'cuda' or 'cpu'. Auto-detects if None.
            min_face_size: Minimum face size in pixels to detect.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.mtcnn = MTCNN(
            image_size=299,          # XceptionNet input size
            margin=20,               # Padding around detected face
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,       # Normalize to [-1, 1]
            device=self.device,
            keep_all=True            # Detect all faces in frame
        )

    def detect_faces(self, image: Image.Image) -> Tuple[List[torch.Tensor], List[list], List[float]]:
        """
        Detect and extract face regions from an image.

        Args:
            image: PIL Image to analyze.

        Returns:
            Tuple of:
                - faces: List of face tensors (3, 299, 299), normalized [-1, 1]
                - boxes: List of bounding boxes [x1, y1, x2, y2]
                - confidences: List of detection confidence scores
        """
        # Detect faces
        boxes, probs = self.mtcnn.detect(image)

        faces = []
        valid_boxes = []
        confidences = []

        if boxes is not None and len(boxes) > 0:
            for i, (box, prob) in enumerate(zip(boxes, probs)):
                if prob < 0.5:
                    continue

                # Extract and resize face region
                face = self._extract_face(image, box)
                if face is not None:
                    faces.append(face)
                    valid_boxes.append(box.tolist())
                    confidences.append(float(prob))

        return faces, valid_boxes, confidences

    def _extract_face(self, image: Image.Image, box: np.ndarray) -> Optional[torch.Tensor]:
        """
        Extract and preprocess a single face region.

        Args:
            image: Source PIL Image.
            box: Bounding box [x1, y1, x2, y2].

        Returns:
            Preprocessed face tensor (3, 299, 299) or None if extraction fails.
        """
        try:
            x1, y1, x2, y2 = [int(b) for b in box]

            # Add margin
            w, h = image.size
            margin = int(max(x2 - x1, y2 - y1) * 0.1)
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin)
            x2 = min(w, x2 + margin)
            y2 = min(h, y2 + margin)

            face_crop = image.crop((x1, y1, x2, y2))
            face_crop = face_crop.resize((299, 299), Image.BILINEAR)

            # Convert to tensor and normalize to [-1, 1]
            face_array = np.array(face_crop).astype(np.float32)
            face_array = (face_array - 127.5) / 128.0
            face_tensor = torch.from_numpy(face_array).permute(2, 0, 1)  # HWC → CHW

            return face_tensor

        except Exception:
            return None

    def get_full_image_tensor(self, image: Image.Image) -> torch.Tensor:
        """
        Fallback: convert full image to tensor when no faces are detected.
        Used for synthetic image analysis (AI-generated landscapes, objects, etc.).

        Args:
            image: PIL Image.

        Returns:
            Image tensor (3, 299, 299), normalized [-1, 1].
        """
        image_resized = image.resize((299, 299), Image.BILINEAR)
        img_array = np.array(image_resized).astype(np.float32)
        img_array = (img_array - 127.5) / 128.0
        tensor = torch.from_numpy(img_array).permute(2, 0, 1)
        return tensor
