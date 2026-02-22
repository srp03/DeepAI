"""
Noise Pattern & Pixel Correlation Analysis Module.

Analyzes sensor noise characteristics and pixel-level correlation
patterns to detect synthetic imagery artifacts introduced by GAN
generators and image editing pipelines.

Key Signals Detected:
    - Sensor noise inconsistency (real cameras have characteristic noise)
    - GAN pattern repetition (tiling artifacts)
    - Local variance inconsistency across image regions
    - Pixel correlation irregularities (GAN smoothing vs. natural texture)
"""

import numpy as np
from PIL import Image
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class NoiseAnalyzer:
    """
    Pixel-level noise pattern anomaly detector.

    DSLR and smartphone cameras produce characteristic stochastic noise
    following known photon shot noise and read noise distributions.
    GAN generators produce images with systematically different noise
    characteristics — often too smooth or with synthetic repetitive patterns.
    """

    PATCH_SIZE = 32              # Block size for local analysis
    VARIANCE_RATIO_THRESHOLD = 3.5  # Max ratio of local variance ranges in natural images

    def analyze(self, image: Image.Image) -> float:
        """
        Compute noise artifact score for an image region.

        Args:
            image: PIL Image (face crop or full image), RGB.

        Returns:
            Noise artifact score ∈ [0.0, 1.0].
            Higher = more artifacts (more likely synthetic).
        """
        try:
            # Resize for standardized analysis
            img = image.resize((256, 256), Image.BILINEAR)
            img_array = np.array(img).astype(np.float64)

            # Work in luminance channel for noise analysis
            if img_array.ndim == 3:
                luminance = 0.299 * img_array[:, :, 0] + \
                            0.587 * img_array[:, :, 1] + \
                            0.114 * img_array[:, :, 2]
            else:
                luminance = img_array

            # Extract noise residual via high-pass filtering
            noise_residual = self._extract_noise_residual(luminance)

            # Compute analysis scores
            local_var_score = self._local_variance_inconsistency(noise_residual)
            correlation_score = self._pixel_correlation_score(noise_residual)
            pattern_score = self._repetition_pattern_score(luminance)

            # Weighted combination
            raw_score = (
                local_var_score * 0.40 +
                correlation_score * 0.35 +
                pattern_score * 0.25
            )

            anomaly_score = float(np.clip(raw_score, 0.0, 1.0))
            logger.debug(f"Noise scores — LocalVar: {local_var_score:.3f}, "
                         f"Corr: {correlation_score:.3f}, Pattern: {pattern_score:.3f} "
                         f"→ {anomaly_score:.4f}")

            return anomaly_score

        except Exception as e:
            logger.warning(f"Noise analysis failed: {e}. Returning neutral score.")
            return 0.3  # Neutral fallback

    def _extract_noise_residual(self, luminance: np.ndarray) -> np.ndarray:
        """
        Extract noise residual using a simple high-pass filter.
        Noise residual = original - low_frequency (3x3 mean blur).
        """
        kernel_size = 3
        from scipy.ndimage import uniform_filter
        try:
            from scipy.ndimage import uniform_filter
            smoothed = uniform_filter(luminance, size=kernel_size)
        except ImportError:
            # Manual box filter fallback
            pad = kernel_size // 2
            padded = np.pad(luminance, pad, mode='reflect')
            smoothed = np.zeros_like(luminance)
            for i in range(kernel_size):
                for j in range(kernel_size):
                    smoothed += padded[i:i + luminance.shape[0], j:j + luminance.shape[1]]
            smoothed /= kernel_size ** 2

        return luminance - smoothed

    def _local_variance_inconsistency(self, noise: np.ndarray) -> float:
        """
        Detect local variance inconsistency across image blocks.

        Real photographs: noise variance varies smoothly across the image
        (ISO noise, lens vignetting effects are predictable).
        Synthetic images: noise variance can be very uniform
        (too smooth = GAN) or wildly inconsistent (compositing seams).
        """
        h, w = noise.shape
        patch = self.PATCH_SIZE
        variances = []

        for y in range(0, h - patch, patch):
            for x in range(0, w - patch, patch):
                block = noise[y:y + patch, x:x + patch]
                variances.append(np.var(block))

        if len(variances) < 2:
            return 0.3

        variances = np.array(variances)
        cv = np.std(variances) / (np.mean(variances) + 1e-10)  # Coefficient of variation

        # Natural images: CV typically 0.5–2.0
        # Too low (too uniform) or too high (compositing) = suspicious
        if cv < 0.3:
            # Too uniform = GAN smoothness artifact
            score = (0.3 - cv) / 0.3
        elif cv > 4.0:
            # Too inconsistent = compositing or selective editing
            score = min(1.0, (cv - 4.0) / 4.0)
        else:
            score = 0.0

        return float(np.clip(score, 0.0, 1.0))

    def _pixel_correlation_score(self, noise: np.ndarray) -> float:
        """
        Analyze pixel-level correlation structure.

        GAN generators produce images with characteristic over-smoothed
        or incorrectly correlated noise due to generator architecture.
        """
        flat = noise.flatten()

        if len(flat) < 4:
            return 0.3

        # Compute lag-1 autocorrelation of noise residual
        n = len(flat)
        mean = np.mean(flat)
        variance = np.var(flat)

        if variance < 1e-10:
            return 0.8  # No variance = completely synthetic/flat

        centered = flat - mean
        autocorr = np.dot(centered[:-1], centered[1:]) / ((n - 1) * variance)

        # Natural noise: autocorrelation near 0 (independent)
        # Over-smoothed (GAN): autocorrelation too high (>0.25)
        # Edge-enhanced (sharpening): autocorrelation too negative (<-0.15)
        if autocorr > 0.25:
            return float(min(1.0, (autocorr - 0.25) / 0.75))
        elif autocorr < -0.15:
            return float(min(1.0, (-autocorr - 0.15) / 0.85))
        else:
            return 0.0

    def _repetition_pattern_score(self, luminance: np.ndarray) -> float:
        """
        Detect periodic repetition patterns characteristic of GAN tiling
        or copy-paste compositing.

        Uses patch-level self-similarity analysis.
        """
        h, w = luminance.shape
        patch = 32
        patches = []

        for y in range(0, h - patch, patch * 2):
            for x in range(0, w - patch, patch * 2):
                block = luminance[y:y + patch, x:x + patch]
                patches.append(block.flatten())

        if len(patches) < 3:
            return 0.2

        patches = np.array(patches, dtype=np.float32)

        # Compute pairwise normalized cross-correlation
        norms = np.linalg.norm(patches, axis=1, keepdims=True)
        norms = np.where(norms < 1e-6, 1e-6, norms)
        normalized = patches / norms

        similarity_matrix = np.dot(normalized, normalized.T)
        np.fill_diagonal(similarity_matrix, 0)  # Exclude self-similarity

        max_similarity = float(np.max(np.abs(similarity_matrix)))

        # Natural images: patch self-similarity usually < 0.7
        # GAN tiling / copy-paste: can be > 0.85
        if max_similarity > 0.85:
            return float(min(1.0, (max_similarity - 0.85) / 0.15))
        else:
            return 0.0
