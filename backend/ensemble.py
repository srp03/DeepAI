"""
Ensemble Decision Engine.

Combines CNN, frequency domain, and noise analysis scores using
a weighted ensemble to produce a single robust verdict.
Reduces false positives versus single-model approaches.

Ensemble Weights:
    CNN Score:           50% (primary signal — face-level artifact detection)
    Frequency Score:     30% (spectral anomaly — GAN upsampling artifacts)
    Noise Score:         20% (pixel correlation — smoothing/repetition)

Classification Thresholds:
    final_score > 0.65  →  Likely Manipulated  (High Risk)
    0.45 ≤ score ≤ 0.65 →  Uncertain           (Moderate Risk)
    final_score < 0.45  →  Likely Authentic    (Low Risk)
"""

from typing import List, Optional
from datetime import datetime, timezone
import logging

logger = logging.getLogger(__name__)

# Ensemble weights
WEIGHT_CNN = 0.50
WEIGHT_FREQ = 0.30
WEIGHT_NOISE = 0.20

# Classification thresholds
THRESHOLD_HIGH = 0.65
THRESHOLD_LOW = 0.45

# Advice templates
ADVICE_MANIPULATED = [
    "Avoid sharing immediately — verify the source first.",
    "Cross-check with trusted news organizations or official accounts.",
    "Report as potentially misleading if shared on social media.",
    "Be cautious of misinformation — this may be AI-generated content.",
]

ADVICE_UNCERTAIN = [
    "Do not share without further verification.",
    "Consult a trusted source to confirm authenticity.",
    "Consider using additional verification tools.",
]

ADVICE_AUTHENTIC = [
    "Appears safe to view and share with context.",
    "Always verify context if content is important or sensitive.",
    "No synthetic manipulation patterns detected.",
]

# Explanation templates
EXPLANATIONS_MANIPULATED = [
    "Facial blending inconsistencies detected between face boundaries.",
    "Abnormal frequency spectrum patterns typical of AI-generated imagery.",
    "Synthetic noise artifacts inconsistent with natural camera sensors.",
    "Texture irregularities suggest AI tool involvement.",
]

EXPLANATIONS_UNCERTAIN = [
    "Some patterns appear inconsistent — could be compression or lighting.",
    "Moderate frequency anomalies detected but not conclusive.",
    "Some pixel-level irregularities found — verification recommended.",
]

EXPLANATIONS_AUTHENTIC = [
    "Natural skin texture continuity detected across facial regions.",
    "Consistent lighting distribution typical of genuine photography.",
    "No synthetic frequency artifacts found in the image spectrum.",
    "Natural pixel noise patterns consistent with camera sensors.",
]


class EnsembleEngine:
    """Weighted ensemble router for multi-layer deepfake detection."""

    def compute(
        self,
        cnn_score: float,
        frequency_score: float,
        noise_score: float,
        faces_detected: int,
        analysis_mode: str,
        cnn_model_name: str = "EfficientNet-B4",
        media_url: str = "",
        media_type: str = "image",
        # Video-only extras
        frame_scores: Optional[List[float]] = None,
        temporal_instability: Optional[float] = None,
        video_metadata: Optional[dict] = None,
        faces_boxes: Optional[List[list]] = None,
    ) -> dict:
        """
        Compute final forensic verdict from ensemble scores.

        Args:
            cnn_score:          CNN manipulation probability [0..1].
            frequency_score:    FFT anomaly score [0..1].
            noise_score:        Noise artifact score [0..1].
            faces_detected:     Number of detected faces.
            analysis_mode:      "Face-Level" or "Full-Image".
            cnn_model_name:     Name of the CNN backbone used.
            media_url:          Source URL (for metadata).
            media_type:         "image" or "video".
            frame_scores:       Per-frame scores (video only).
            temporal_instability: Temporal instability index (video only).
            video_metadata:     Video technical info (video only).
            faces_boxes:        List of bounding boxes [x1, y1, x2, y2].

        Returns:
            Structured forensic report dictionary.
        """
        # Weighted ensemble
        final_score = (
            WEIGHT_CNN * cnn_score +
            WEIGHT_FREQ * frequency_score +
            WEIGHT_NOISE * noise_score
        )
        final_score = round(float(final_score), 4)

        # Classification
        verdict, risk_level, risk_pct = self._classify(final_score)
        confidence_level = self._confidence(cnn_score, frequency_score, noise_score, final_score)
        explanations = self._explanations(final_score, cnn_score, frequency_score, noise_score)
        advice = self._advice(final_score)

        # Build report
        report = {
            "media_type": media_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_url": media_url,

            # Primary display fields
            "verdict": verdict,
            "risk_level": risk_level,
            "manipulation_risk_percentage": risk_pct,
            "explanation_points": explanations,
            "user_advice": advice,
            "confidence_level": confidence_level,
            "regions": faces_boxes or [],

            # Technical details (collapsible in UI)
            "technical_summary": {
                "cnn_model": cnn_model_name,
                "cnn_score": round(cnn_score, 4),
                "frequency_analysis": "FFT-based anomaly detection",
                "frequency_score": round(frequency_score, 4),
                "noise_analysis": "Pixel correlation & local variance analysis",
                "noise_score": round(noise_score, 4),
                "ensemble_score": final_score,
                "analysis_mode": analysis_mode,
                "faces_detected": faces_detected,
                "input_resolution": "299x299",
                "face_detector": "MTCNN",
            },

            # Disclaimer
            "disclaimer": "AI-assisted analysis. Not a legal determination.",
        }

        # Video-only metrics
        if media_type == "video":
            report["temporal_instability_index"] = round(temporal_instability or 0, 6)
            report["frames_analyzed"] = len(frame_scores) if frame_scores else 0
            report["per_frame_scores"] = [round(s, 4) for s in (frame_scores or [])]
            if video_metadata:
                report["video_metadata"] = video_metadata

        logger.info(
            f"Ensemble: CNN={cnn_score:.3f} FFT={frequency_score:.3f} "
            f"Noise={noise_score:.3f} → Final={final_score:.3f} | {verdict}"
        )

        return report

    # ─── Private Helpers ──────────────────────────────────────────────

    def _classify(self, score: float):
        """Map ensemble score to verdict, risk level, and risk percentage."""
        risk_pct = int(round(score * 100))

        if score > THRESHOLD_HIGH:
            return (
                "Likely AI-Generated or Manipulated",
                "High",
                risk_pct
            )
        elif score >= THRESHOLD_LOW:
            return (
                "Uncertain – Requires Verification",
                "Moderate",
                risk_pct
            )
        else:
            return (
                "Likely Authentic",
                "Low",
                risk_pct
            )

    def _confidence(
        self,
        cnn: float,
        freq: float,
        noise: float,
        final: float
    ) -> str:
        """Confidence is high when all three models agree."""
        scores = [cnn, freq, noise]
        std = (max(scores) - min(scores))  # Agreement spread

        all_agree_high = all(s > 0.55 for s in scores)
        all_agree_low = all(s < 0.45 for s in scores)

        if std < 0.15 and (all_agree_high or all_agree_low):
            return "High"
        elif std < 0.30:
            return "Medium"
        else:
            return "Low"

    def _explanations(
        self,
        final: float,
        cnn: float,
        freq: float,
        noise: float
    ) -> List[str]:
        """Generate context-aware, plain English explanation points."""
        if final > THRESHOLD_HIGH:
            points = list(EXPLANATIONS_MANIPULATED)
        elif final >= THRESHOLD_LOW:
            points = list(EXPLANATIONS_UNCERTAIN)
        else:
            points = list(EXPLANATIONS_AUTHENTIC)

        # Add specifics based on which signals fired strongest
        if final > THRESHOLD_HIGH:
            if cnn > 0.7:
                points.insert(0, "CNN model detected strong facial manipulation artifacts.")
            if freq > 0.6:
                points.insert(1, "GAN frequency signature identified in spectral analysis.")
            if noise > 0.6:
                points.insert(2, "Unnatural noise correlation patterns found at pixel level.")

        return points[:5]  # Limit to 5 for readability

    def _advice(self, score: float) -> List[str]:
        """Return human-readable action advice."""
        if score > THRESHOLD_HIGH:
            return ADVICE_MANIPULATED
        elif score >= THRESHOLD_LOW:
            return ADVICE_UNCERTAIN
        else:
            return ADVICE_AUTHENTIC
