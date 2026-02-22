"""
AI Digital Forensics Engine — FastAPI Backend (Ensemble v2).

Research-grade multi-layer deepfake detection system.
Combines CNN (EfficientNet-B4), FFT frequency analysis,
and pixel noise analysis into a weighted ensemble verdict.
"""

import os
import tempfile
import logging
import requests as http_requests
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from contextlib import asynccontextmanager
from PIL import Image

from face_detector import FaceDetector
from detector import DeepfakeDetector
from frequency_analyzer import FrequencyAnalyzer
from noise_analyzer import NoiseAnalyzer
from ensemble import EnsembleEngine
from video_processor import VideoProcessor
from scraper import MediaScraper, is_html_page

# ─── Logging ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-22s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("forensics-api")

# ─── Global Pipeline Components ──────────────────────────────────
face_detector: Optional[FaceDetector] = None
deepfake_detector: Optional[DeepfakeDetector] = None
frequency_analyzer: Optional[FrequencyAnalyzer] = None
noise_analyzer: Optional[NoiseAnalyzer] = None
ensemble_engine: Optional[EnsembleEngine] = None
video_processor: Optional[VideoProcessor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all ML components on startup."""
    global face_detector, deepfake_detector, frequency_analyzer
    global noise_analyzer, ensemble_engine, video_processor

    logger.info("=" * 60)
    logger.info("  AI Digital Forensics Engine v2 — Initializing")
    logger.info("=" * 60)

    face_detector = FaceDetector()
    logger.info("✓ MTCNN Face Detector loaded")

    # Optional: load fine-tuned weights if present
    weights = "models/efficientnet_deepfake.pth"
    deepfake_detector = DeepfakeDetector(
        weights_path=weights if os.path.exists(weights) else None
    )
    logger.info("✓ EfficientNet-B4 CNN Detector loaded")

    frequency_analyzer = FrequencyAnalyzer()
    logger.info("✓ FFT Frequency Analyzer ready")

    noise_analyzer = NoiseAnalyzer()
    logger.info("✓ Noise Pattern Analyzer ready")

    ensemble_engine = EnsembleEngine()
    logger.info("✓ Ensemble Decision Engine ready (CNN:50% + FFT:30% + Noise:20%)")

    video_processor = VideoProcessor(target_frames=15)
    logger.info("✓ Video Frame Processor initialized (15 frames)")

    logger.info("=" * 60)
    logger.info("  All systems operational — Ready for forensic analysis")
    logger.info("=" * 60)

    yield
    logger.info("Shutting down forensics engine...")


# ─── FastAPI App ─────────────────────────────────────────────────
app = FastAPI(
    title="AI Digital Forensics Engine",
    description="Multi-layer ensemble deepfake & synthetic media detection API",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Models ──────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    url: str
    media_type: Optional[str] = "image"


# ─── Endpoints ───────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    return {
        "status": "operational",
        "engine": "AI Digital Forensics Engine",
        "version": "2.0.0",
        "layers": ["EfficientNet-B4 CNN", "FFT Frequency Analysis", "Noise Pattern Analysis"]
    }


@app.post("/analyze")
async def analyze_media(request: AnalyzeRequest):
    """
    Analyze media using multi-layer ensemble deepfake detection.
    Supports both direct media URLs and HTML page URLs (autoscrape).
    """
    try:
        # Check if URL is an HTML page or direct media
        if is_html_page(request.url):
            logger.info(f"[PAGE] Scraper triggered for: {request.url}")
            scraper = MediaScraper(max_items=10) # Limit for speed
            media_items = scraper.scrape(request.url)

            if not media_items:
                return [] # No media found

            results = []
            # Run batch analysis
            for item in media_items:
                try:
                    if item["type"] == "video":
                        report = await _analyze_video(item["url"])
                    else:
                        report = await _analyze_image(item["url"])
                    results.append(report)
                except Exception as e:
                    logger.warning(f"Failed analysis for {item['url']}: {e}")
            
            return results

        # Single media analysis
        logger.info(f"[{request.media_type.upper()}] Analysis: {request.url[:80]}...")
        if request.media_type.lower() == "video":
            report = await _analyze_video(request.url)
        else:
            report = await _analyze_image(request.url)

        logger.info(f"Verdict: {report.get('verdict')} | "
                     f"Risk: {report.get('manipulation_risk_percentage')}%")
        
        # Consistent return format (always a list as per new requirements)
        return [report]

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")


# ─── Image Pipeline ──────────────────────────────────────────────
async def _analyze_image(url: str) -> dict:
    """
    Full image forensic pipeline:
    1. Download → 2. Detect faces → 3. CNN score → 4. FFT score
    → 5. Noise score → 6. Ensemble verdict
    """
    image = _download_image(url)

    # Face detection
    faces, boxes, _ = face_detector.detect_faces(image)
    n_faces = len(faces)
    analysis_mode = "Face-Level" if n_faces > 0 else "Full-Image"

    # Choose analysis region
    if n_faces > 0:
        # Primary face for frequency/noise analysis (largest face)
        analysis_face_pil = _tensor_to_pil(faces[0]) if hasattr(faces[0], 'numpy') else None
        # CNN on all detected faces
        cnn_scores = deepfake_detector.predict_batch(faces)
        cnn_score = float(max(cnn_scores))
    else:
        # No faces — analyze full image
        full_tensor = face_detector.get_full_image_tensor(image)
        cnn_score = deepfake_detector.predict(full_tensor)
        analysis_face_pil = image.resize((299, 299))
        n_faces = 0

    # Frequency & noise analysis on the image/face region
    analysis_img = analysis_face_pil if analysis_face_pil else image
    freq_score = frequency_analyzer.analyze(analysis_img)
    noise_score = noise_analyzer.analyze(analysis_img)

    logger.info(f"Layer scores → CNN: {cnn_score:.4f} | FFT: {freq_score:.4f} | Noise: {noise_score:.4f}")

    # Ensemble decision
    report = ensemble_engine.compute(
        cnn_score=cnn_score,
        frequency_score=freq_score,
        noise_score=noise_score,
        faces_detected=n_faces,
        analysis_mode=analysis_mode,
        cnn_model_name=deepfake_detector.model_name,
        media_url=url,
        media_type="image",
        faces_boxes=boxes if n_faces > 0 else [],
    )

    return report


# ─── Video Pipeline ──────────────────────────────────────────────
async def _analyze_video(url: str) -> dict:
    """
    Full video forensic pipeline on 15 evenly spaced frames.
    """
    video_path = _download_video(url)

    try:
        metadata = video_processor.get_video_metadata(video_path)
        frames = video_processor.extract_frames(video_path)
        logger.info(f"Extracted {len(frames)} frames for analysis")

        frame_cnn_scores = []
        frame_freq_scores = []
        frame_noise_scores = []
        total_faces = 0

        for i, frame in enumerate(frames):
            faces, _, _ = face_detector.detect_faces(frame)
            total_faces += len(faces)

            if faces:
                cnn_scores = deepfake_detector.predict_batch(faces)
                frame_cnn = max(cnn_scores)
                analysis_img = frame.resize((299, 299))
            else:
                full_t = face_detector.get_full_image_tensor(frame)
                frame_cnn = deepfake_detector.predict(full_t)
                analysis_img = frame.resize((299, 299))

            frame_freq = frequency_analyzer.analyze(analysis_img)
            frame_noise = noise_analyzer.analyze(analysis_img)

            frame_cnn_scores.append(frame_cnn)
            frame_freq_scores.append(frame_freq)
            frame_noise_scores.append(frame_noise)

            logger.info(f"  Frame {i+1}/{len(frames)}: "
                         f"CNN={frame_cnn:.3f} FFT={frame_freq:.3f} Noise={frame_noise:.3f}")

        # Aggregate
        cnn_score = float(np.mean(frame_cnn_scores))
        freq_score = float(np.mean(frame_freq_scores))
        noise_score = float(np.mean(frame_noise_scores))
        temporal_instability = float(np.var(frame_cnn_scores))

        # Per-frame ensemble scores
        frame_scores = [
            round(0.5 * c + 0.3 * f + 0.2 * n, 4)
            for c, f, n in zip(frame_cnn_scores, frame_freq_scores, frame_noise_scores)
        ]

        analysis_mode = "Face-Level" if total_faces > 0 else "Full-Image"

        report = ensemble_engine.compute(
            cnn_score=cnn_score,
            frequency_score=freq_score,
            noise_score=noise_score,
            faces_detected=total_faces,
            analysis_mode=analysis_mode,
            cnn_model_name=deepfake_detector.model_name,
            media_url=url,
            media_type="video",
            frame_scores=frame_scores,
            temporal_instability=temporal_instability,
            video_metadata=metadata,
            faces_boxes=[],  # Video region highlighting not yet implemented
        )

        return report

    finally:
        if os.path.exists(video_path):
            os.unlink(video_path)


# ─── Utilities ───────────────────────────────────────────────────
def _download_image(url: str) -> Image.Image:
    try:
        headers = {"User-Agent": "Mozilla/5.0 (AI Digital Forensics Engine)"}
        r = http_requests.get(url, headers=headers, timeout=30, stream=True)
        r.raise_for_status()
        img = Image.open(r.raw).convert("RGB")
        logger.info(f"Downloaded image: {img.size[0]}x{img.size[1]}px")
        return img
    except Exception as e:
        raise ValueError(f"Failed to download image: {e}")


def _download_video(url: str) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0 (AI Digital Forensics Engine)"}
        r = http_requests.get(url, headers=headers, timeout=120, stream=True)
        r.raise_for_status()
        suffix = ".mp4"
        for ext in [".webm", ".avi", ".mov"]:
            if ext in url.lower():
                suffix = ext
                break
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        for chunk in r.iter_content(8192):
            tmp.write(chunk)
        tmp.close()
        logger.info(f"Downloaded video: {os.path.getsize(tmp.name) / 1e6:.1f} MB")
        return tmp.name
    except Exception as e:
        raise ValueError(f"Failed to download video: {e}")


def _tensor_to_pil(tensor) -> Optional[Image.Image]:
    """Convert a face tensor back to PIL Image for frequency/noise analysis."""
    try:
        arr = tensor.numpy()
        # Denormalize from [-1, 1] → [0, 255]
        arr = ((arr * 128.0) + 127.5).astype("uint8")
        arr = arr.transpose(1, 2, 0)  # CHW → HWC
        return Image.fromarray(arr, mode="RGB")
    except Exception:
        return None


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
