"""
Video Processing Module — Frame Extraction Pipeline.

Extracts evenly spaced frames from video files using OpenCV
for downstream per-frame deepfake analysis.
"""

import cv2
import numpy as np
from PIL import Image
from typing import List, Optional
import logging
import os

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Handles video frame extraction for forensic analysis."""

    def __init__(self, target_frames: int = 15):
        """
        Initialize the video processor.

        Args:
            target_frames: Number of evenly spaced frames to extract (default: 15).
        """
        self.target_frames = target_frames

    def extract_frames(self, video_path: str, n_frames: Optional[int] = None) -> List[Image.Image]:
        """
        Extract evenly spaced frames from a video file.

        Algorithm:
            1. Open video, get total frame count and FPS.
            2. Compute frame indices: evenly spaced across video duration.
            3. Seek to each index, decode frame, convert BGR→RGB→PIL.

        Args:
            video_path: Path to the video file.
            n_frames: Number of frames to extract. Uses self.target_frames if None.

        Returns:
            List of PIL Images (RGB), one per extracted frame.

        Raises:
            ValueError: If video cannot be opened or has no frames.
        """
        if n_frames is None:
            n_frames = self.target_frames

        if not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if total_frames <= 0:
            cap.release()
            raise ValueError(f"Video has no readable frames: {video_path}")

        logger.info(f"Video info: {total_frames} frames, {fps:.1f} FPS, "
                     f"duration: {total_frames / fps:.1f}s")

        # Compute evenly spaced frame indices
        if total_frames <= n_frames:
            frame_indices = list(range(total_frames))
        else:
            frame_indices = np.linspace(0, total_frames - 1, n_frames, dtype=int).tolist()

        logger.info(f"Extracting {len(frame_indices)} frames at indices: {frame_indices}")

        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # BGR → RGB → PIL
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                frames.append(pil_image)
            else:
                logger.warning(f"Failed to read frame at index {idx}")

        cap.release()

        if not frames:
            raise ValueError("No frames could be extracted from video")

        logger.info(f"Successfully extracted {len(frames)} frames")
        return frames

    def get_video_metadata(self, video_path: str) -> dict:
        """
        Extract video metadata without frame extraction.

        Args:
            video_path: Path to the video file.

        Returns:
            Dictionary with video properties.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"error": "Cannot open video"}

        metadata = {
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": round(cap.get(cv2.CAP_PROP_FPS), 2),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration_seconds": round(
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / max(cap.get(cv2.CAP_PROP_FPS), 1), 2
            ),
            "codec": self._decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))
        }

        cap.release()
        return metadata

    @staticmethod
    def _decode_fourcc(fourcc: int) -> str:
        """Decode OpenCV FourCC integer to string."""
        return "".join([chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)])
