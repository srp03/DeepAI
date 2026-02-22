# AI Digital Forensics Engine

**Research-grade deepfake & synthetic media detection system** with a FastAPI backend and Chrome Extension (Manifest V3) frontend.

---

## Architecture

```
┌─────────────────────────┐     HTTP POST      ┌─────────────────────────┐
│   Chrome Extension      │  ──────────────→    │   FastAPI Backend       │
│   (Manifest V3)         │                     │                        │
│                         │     JSON Report     │  ┌── MTCNN Face Det.   │
│  • Right-click → Analyze│  ←──────────────    │  ├── XceptionNet Model │
│  • URL input            │                     │  ├── Video Frame Ext.  │
│  • Forensic report UI   │                     │  └── Report Generator  │
└─────────────────────────┘                     └─────────────────────────┘
```

## Tech Stack

| Component          | Technology                              |
| ------------------ | --------------------------------------- |
| Backend Framework  | Python + FastAPI                        |
| Deepfake Detection | XceptionNet (pretrained via `timm`)     |
| Face Detection     | MTCNN (`facenet-pytorch`)               |
| Video Processing   | OpenCV (`opencv-python-headless`)       |
| Frontend           | Chrome Extension (Manifest V3)          |
| UI Design          | Custom CSS, Inter font, violet accent   |

## Folder Structure

```
DeepAi/
├── backend/
│   ├── main.py                  # FastAPI app, /analyze endpoint
│   ├── detector.py              # XceptionNet deepfake classifier
│   ├── face_detector.py         # MTCNN face detection
│   ├── video_processor.py       # Video frame extraction
│   ├── report_generator.py      # Forensic report builder
│   ├── requirements.txt         # Python dependencies
│   └── models/
│       └── download_weights.py  # Optional weight manager
├── extension/
│   ├── manifest.json            # Manifest V3 config
│   ├── popup.html               # Extension popup UI
│   ├── popup.css                # Premium white-themed styles
│   ├── popup.js                 # Analysis controller
│   ├── background.js            # Context menu service worker
│   └── icons/                   # Extension icons
└── README.md
```

---

## Getting Started

### 1. Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Start server
python main.py
```

The API will be available at `http://localhost:8000`. Visit `http://localhost:8000/docs` for the Swagger UI.

### 2. Chrome Extension Setup

1. Open Chrome/Brave → `chrome://extensions/`
2. Enable **Developer Mode** (top-right toggle)
3. Click **Load Unpacked** → select the `extension/` folder
4. The extension icon appears in your toolbar

### 3. Usage

- **Popup**: Click the extension icon → paste an image/video URL → click "Analyze Media"
- **Right-click**: Right-click any image on a webpage → "Analyze with AI Forensics"

---

## API Endpoints

### `GET /health`
Health check. Returns engine status.

### `POST /analyze`
Analyze media for deepfake/synthetic content.

**Request:**
```json
{
  "url": "https://example.com/image.jpg",
  "media_type": "image"
}
```

**Image Response:**
```json
{
  "media_type": "image",
  "authenticity_score": 0.8734,
  "manipulation_likelihood": 0.1266,
  "confidence_level": "Low",
  "manipulation_type": "Authentic — No Manipulation Detected",
  "faces_detected": 1,
  "per_face_scores": [0.1266],
  "analysis_summary": "Forensic analysis complete. 1 face region(s) detected..."
}
```

**Video Response:**
```json
{
  "media_type": "video",
  "authenticity_score": 0.4521,
  "manipulation_likelihood": 0.5479,
  "confidence": 0.6832,
  "confidence_level": "Medium",
  "temporal_instability_index": 0.034219,
  "manipulation_type": "Possible Manipulation Detected",
  "frames_analyzed": 15,
  "analysis_summary": "Video forensic analysis complete. 15 frames analyzed..."
}
```

---

## Detection Pipeline

### Image Pipeline
1. Download image from URL
2. Detect face regions using MTCNN
3. Run XceptionNet classifier on each face crop
4. Aggregate scores → generate forensic report

### Video Pipeline
1. Download video to temp file
2. Extract 15 evenly spaced frames (OpenCV)
3. Per-frame: face detection → deepfake classification
4. Compute **Temporal Manipulation Instability Index** (variance across frame scores)
5. Generate forensic report with temporal analysis

---

## Notes

- **No training required** — uses ImageNet-pretrained XceptionNet backbone via `timm`
- **Fine-tuned weights** — optionally place `.pth` weights at `backend/models/xception_deepfake.pth`
- **GPU support** — automatically uses CUDA if available, falls back to CPU
- **Hackathon-ready** — works out of the box for demo/research purposes
