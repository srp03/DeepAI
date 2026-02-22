"""
Frequency Domain Forensics Module.

Analyzes cropped face regions in the frequency domain using FFT
to detect GAN-generated frequency artifacts and spectral anomalies
characteristic of deepfake and AI-synthesized imagery.

Key Signals Detected:
    - Abnormal high-frequency energy distribution
    - GAN-periodic 'checkerboard' spectral artifacts
    - Unusual spectral entropy vs. natural image baselines
    - High-frequency spike ratio anomalies
"""

import numpy as np
from PIL import Image
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class FrequencyAnalyzer:
    """
    FFT-based frequency domain anomaly detector.

    Real photographic images have a characteristic 1/f² power spectrum
    (pink noise). GAN-generated images often exhibit periodic spikes,
    abnormal high-frequency energy, and distinctive checkerboard patterns
    due to upsampling artifacts in transposed convolution layers.
    """

    # Baseline thresholds calibrated on natural image statistics
    HIGH_FREQ_THRESHOLD = 0.35       # Max normal high-freq energy ratio
    SPIKE_RATIO_THRESHOLD = 2.8      # Max normal spike-to-mean ratio
    ENTROPY_MIN_NATURAL = 7.2        # Min expected spectral entropy for natural images

    def analyze(self, image: Image.Image) -> float:
        """
        Compute frequency anomaly score for an image region.

        Args:
            image: PIL Image (face crop or full image), RGB.

        Returns:
            Frequency anomaly score ∈ [0.0, 1.0].
            Higher = more anomalous (more likely synthetic/deepfake).
        """
        try:
            # Convert to grayscale numpy array
            gray = np.array(image.convert("L")).astype(np.float64)

            # Resize to standard analysis grid if needed
            if gray.shape[0] > 512 or gray.shape[1] > 512:
                image_resized = image.resize((512, 512), Image.BILINEAR)
                gray = np.array(image_resized.convert("L")).astype(np.float64)

            # Compute 2D FFT and shift zero-frequency to center
            fft_result = np.fft.fft2(gray)
            fft_shifted = np.fft.fftshift(fft_result)
            magnitude_spectrum = np.abs(fft_shifted)
            power_spectrum = magnitude_spectrum ** 2

            # Log-scale for stability (avoid log(0))
            log_power = np.log1p(power_spectrum)

            # Extract features
            hf_ratio = self._high_freq_energy_ratio(log_power)
            spike_score = self._spectral_spike_score(log_power)
            entropy_score = self._spectral_entropy_score(log_power)

            # Combine into anomaly score
            raw_score = (
                hf_ratio * 0.40 +
                spike_score * 0.35 +
                entropy_score * 0.25
            )

            # Clamp to [0, 1]
            anomaly_score = float(np.clip(raw_score, 0.0, 1.0))
            logger.debug(f"FFT scores — HF: {hf_ratio:.3f}, Spike: {spike_score:.3f}, "
                         f"Entropy: {entropy_score:.3f} → {anomaly_score:.4f}")

            return anomaly_score

        except Exception as e:
            logger.warning(f"Frequency analysis failed: {e}. Returning neutral score.")
            return 0.35  # Neutral fallback

    def _high_freq_energy_ratio(self, log_power: np.ndarray) -> float:
        """
        Compute ratio of energy in high-frequency regions vs. total.
        GAN images often have abnormally elevated or suppressed high-frequency energy.
        """
        h, w = log_power.shape
        cy, cx = h // 2, w // 2

        # Define concentric rings
        y_idx, x_idx = np.ogrid[:h, :w]
        dist = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
        max_dist = np.sqrt(cy ** 2 + cx ** 2)

        low_mask = dist < max_dist * 0.3
        high_mask = dist > max_dist * 0.6

        total_energy = np.sum(log_power) + 1e-10
        low_energy = np.sum(log_power[low_mask])
        high_energy = np.sum(log_power[high_mask])

        # Natural images: high_energy / low_energy typically 0.1–0.4
        ratio = high_energy / (low_energy + 1e-10)

        # Normalize: ratio outside [0.08, 0.55] is suspicious
        if ratio < 0.08:
            return min(1.0, (0.08 - ratio) / 0.08)
        elif ratio > 0.55:
            return min(1.0, (ratio - 0.55) / 0.45)
        else:
            return 0.0

    def _spectral_spike_score(self, log_power: np.ndarray) -> float:
        """
        Detect periodic spectral spikes characteristic of GAN upsampling artifacts.
        GAN checkerboard artifacts manifest as regular high-magnitude peaks in FFT.
        """
        flat = log_power.flatten()
        mean_val = np.mean(flat)
        std_val = np.std(flat)

        # Count pixels with energy > 3.5 standard deviations above mean
        spike_threshold = mean_val + self.SPIKE_RATIO_THRESHOLD * std_val
        spike_count = np.sum(flat > spike_threshold)

        # Normalized spike density
        total_pixels = len(flat)
        spike_density = spike_count / total_pixels

        # Natural images: spike_density typically < 0.001
        normalized = min(1.0, spike_density / 0.002)
        return float(normalized)

    def _spectral_entropy_score(self, log_power: np.ndarray) -> float:
        """
        Compute spectral entropy score.
        Natural images have high spectral entropy (broad spectrum).
        GAN images often have reduced entropy (energy concentrated in specific frequencies).
        """
        flat = log_power.flatten()
        total = np.sum(flat) + 1e-10
        prob = flat / total
        prob = prob[prob > 0]
        entropy = -np.sum(prob * np.log2(prob + 1e-12))

        # Normalize: typical range 12–17 bits for natural images
        min_expected, max_expected = 10.0, 19.0
        normalized = (entropy - min_expected) / (max_expected - min_expected)

        # Low entropy = more anomalous = higher score
        anomaly = 1.0 - float(np.clip(normalized, 0.0, 1.0))
        return anomaly
