"""
Forensic Report Generator — Structured JSON report builder.

Converts raw detection scores into structured forensic analysis reports
with confidence levels, manipulation classification, and detailed summaries.
"""

import numpy as np
from typing import List, Dict, Any
from datetime import datetime, timezone


class ForensicReportGenerator:
    """Generates structured forensic analysis reports from detection scores."""

    # Confidence thresholds
    THRESHOLDS = {
        "high_manipulation": 0.75,
        "medium_manipulation": 0.45,
        "low_manipulation": 0.25,
    }

    def generate_image_report(
        self,
        manipulation_scores: List[float],
        faces_detected: int,
        bounding_boxes: List[list],
        image_url: str = ""
    ) -> Dict[str, Any]:
        """
        Generate forensic report for image analysis.

        Args:
            manipulation_scores: Per-face manipulation probabilities [0..1].
            faces_detected: Number of faces detected.
            bounding_boxes: Face bounding box coordinates.
            image_url: Source image URL for report metadata.

        Returns:
            Structured forensic report dictionary.
        """
        if not manipulation_scores:
            return self._no_detection_report("image", image_url)

        # Aggregate scores
        max_score = float(np.max(manipulation_scores))
        mean_score = float(np.mean(manipulation_scores))
        authenticity_score = round(1.0 - mean_score, 4)

        # Classify
        confidence_level = self._get_confidence_level(max_score)
        manipulation_type = self._classify_manipulation(max_score)

        # Build summary
        summary = self._build_image_summary(
            max_score, mean_score, faces_detected, confidence_level, manipulation_type
        )

        report = {
            "media_type": "image",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_url": image_url,
            "authenticity_score": authenticity_score,
            "manipulation_likelihood": round(mean_score, 4),
            "confidence_level": confidence_level,
            "manipulation_type": manipulation_type,
            "faces_detected": faces_detected,
            "per_face_scores": [round(s, 4) for s in manipulation_scores],
            "face_regions": bounding_boxes,
            "analysis_summary": summary,
            "forensic_metadata": {
                "model": "XceptionNet (ImageNet pretrained)",
                "face_detector": "MTCNN",
                "input_resolution": "299x299",
                "analysis_mode": "face-level" if faces_detected > 0 else "full-image"
            }
        }

        return report

    def generate_video_report(
        self,
        frame_scores: List[float],
        total_frames_analyzed: int,
        video_metadata: dict,
        video_url: str = ""
    ) -> Dict[str, Any]:
        """
        Generate forensic report for video analysis.

        Computes temporal instability index (variance across frames) to detect
        inconsistent manipulation artifacts across the video timeline.

        Args:
            frame_scores: Per-frame manipulation probabilities [0..1].
            total_frames_analyzed: Number of frames processed.
            video_metadata: Video file metadata (fps, duration, etc.).
            video_url: Source video URL for report metadata.

        Returns:
            Structured forensic report dictionary.
        """
        if not frame_scores:
            return self._no_detection_report("video", video_url)

        scores_array = np.array(frame_scores)
        mean_score = float(np.mean(scores_array))
        max_score = float(np.max(scores_array))
        variance = float(np.var(scores_array))
        std_dev = float(np.std(scores_array))

        # Temporal Manipulation Instability Index
        # High variance across frames indicates inconsistent manipulation
        temporal_instability = round(variance, 6)

        authenticity_score = round(1.0 - mean_score, 4)
        confidence = round(self._compute_video_confidence(mean_score, variance), 4)
        confidence_level = self._get_confidence_level(max_score)
        manipulation_type = self._classify_manipulation(mean_score)

        summary = self._build_video_summary(
            mean_score, max_score, temporal_instability,
            total_frames_analyzed, confidence_level, manipulation_type
        )

        report = {
            "media_type": "video",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_url": video_url,
            "authenticity_score": authenticity_score,
            "manipulation_likelihood": round(mean_score, 4),
            "confidence": confidence,
            "confidence_level": confidence_level,
            "temporal_instability_index": temporal_instability,
            "manipulation_type": manipulation_type,
            "frames_analyzed": total_frames_analyzed,
            "per_frame_scores": [round(s, 4) for s in frame_scores],
            "score_statistics": {
                "mean": round(mean_score, 4),
                "max": round(max_score, 4),
                "min": round(float(np.min(scores_array)), 4),
                "std_deviation": round(std_dev, 4),
                "variance": round(variance, 6)
            },
            "analysis_summary": summary,
            "video_metadata": video_metadata,
            "forensic_metadata": {
                "model": "XceptionNet (ImageNet pretrained)",
                "face_detector": "MTCNN",
                "frame_extraction": f"{total_frames_analyzed} evenly spaced frames",
                "temporal_metric": "Temporal Manipulation Instability Index (frame-score variance)"
            }
        }

        return report

    # ─── Private Helpers ──────────────────────────────────────────────

    def _get_confidence_level(self, score: float) -> str:
        if score >= self.THRESHOLDS["high_manipulation"]:
            return "High"
        elif score >= self.THRESHOLDS["medium_manipulation"]:
            return "Medium"
        else:
            return "Low"

    def _classify_manipulation(self, score: float) -> str:
        if score >= self.THRESHOLDS["high_manipulation"]:
            return "Face Swap / Deepfake Likely"
        elif score >= self.THRESHOLDS["medium_manipulation"]:
            return "Possible Manipulation Detected"
        elif score >= self.THRESHOLDS["low_manipulation"]:
            return "Minor Anomalies — Low Risk"
        else:
            return "Authentic — No Manipulation Detected"

    def _compute_video_confidence(self, mean_score: float, variance: float) -> float:
        """
        Compute overall confidence for video verdict.
        High confidence when scores are consistent (low variance) and strongly biased.
        """
        consistency = 1.0 - min(variance * 10, 1.0)  # Lower variance → higher consistency
        signal_strength = abs(mean_score - 0.5) * 2   # Distance from decision boundary
        return (consistency * 0.6 + signal_strength * 0.4)

    def _build_image_summary(
        self, max_score: float, mean_score: float,
        faces: int, confidence: str, manipulation_type: str
    ) -> str:
        face_info = f"{faces} face region(s) detected and analyzed" if faces > 0 else \
                    "No faces detected — full-image analysis performed"
        return (
            f"Forensic analysis complete. {face_info}. "
            f"Peak manipulation score: {max_score:.2%}, mean: {mean_score:.2%}. "
            f"Classification: {manipulation_type} (Confidence: {confidence}). "
            f"Analysis performed using XceptionNet architecture with MTCNN face detection."
        )

    def _build_video_summary(
        self, mean: float, peak: float, instability: float,
        frames: int, confidence: str, manipulation_type: str
    ) -> str:
        temporal_note = (
            "High temporal instability suggests inconsistent frame-level manipulation artifacts."
            if instability > 0.05 else
            "Low temporal instability indicates consistent frame-level characteristics."
        )
        return (
            f"Video forensic analysis complete. {frames} frames analyzed. "
            f"Mean manipulation score: {mean:.2%}, peak: {peak:.2%}. "
            f"Temporal Manipulation Instability Index: {instability:.6f}. "
            f"{temporal_note} "
            f"Classification: {manipulation_type} (Confidence: {confidence})."
        )

    def _no_detection_report(self, media_type: str, url: str) -> Dict[str, Any]:
        return {
            "media_type": media_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_url": url,
            "authenticity_score": None,
            "manipulation_likelihood": None,
            "confidence_level": "N/A",
            "manipulation_type": "Analysis Failed — No Detectable Regions",
            "analysis_summary": "Unable to perform forensic analysis. No face regions or analyzable content detected.",
            "error": True
        }
