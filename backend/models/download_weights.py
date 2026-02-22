"""
Model Weight Download Helper.

Downloads pretrained deepfake detection weights if available.
Falls back gracefully to ImageNet-pretrained XceptionNet via timm.
"""

import os
import logging
import hashlib

logger = logging.getLogger(__name__)

# Directory for cached model weights
WEIGHTS_DIR = os.path.dirname(os.path.abspath(__file__))


def get_weights_path(filename: str = "xception_deepfake.pth") -> str:
    """Get the full path to a weights file in the models directory."""
    return os.path.join(WEIGHTS_DIR, filename)


def weights_exist(filename: str = "xception_deepfake.pth") -> bool:
    """Check if fine-tuned weights are available locally."""
    path = get_weights_path(filename)
    exists = os.path.isfile(path)
    if exists:
        size_mb = os.path.getsize(path) / (1024 * 1024)
        logger.info(f"Found weights: {filename} ({size_mb:.1f} MB)")
    return exists


def download_weights(
    url: str = None,
    filename: str = "xception_deepfake.pth",
    expected_md5: str = None
) -> bool:
    """
    Download pretrained deepfake detection weights.

    This is an OPTIONAL step. The system works with ImageNet-pretrained
    XceptionNet out of the box. Fine-tuned weights improve accuracy but
    are not required for the demo.

    Args:
        url: URL to download weights from.
        filename: Local filename to save as.
        expected_md5: Optional MD5 hash for integrity verification.

    Returns:
        True if weights were downloaded successfully, False otherwise.
    """
    if url is None:
        logger.info("No weight URL configured — using ImageNet-pretrained backbone")
        logger.info("To use fine-tuned weights, provide a URL or place weights at:")
        logger.info(f"  {get_weights_path(filename)}")
        return False

    try:
        import requests

        output_path = get_weights_path(filename)
        logger.info(f"Downloading weights from: {url}")

        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = (downloaded / total_size) * 100
                    if downloaded % (1024 * 1024) < 8192:  # Log every ~1MB
                        logger.info(f"  Progress: {pct:.1f}% ({downloaded // (1024*1024)} MB)")

        # Verify checksum if provided
        if expected_md5:
            md5 = hashlib.md5(open(output_path, "rb").read()).hexdigest()
            if md5 != expected_md5:
                logger.error(f"MD5 mismatch: expected {expected_md5}, got {md5}")
                os.remove(output_path)
                return False

        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        logger.info(f"✓ Weights downloaded: {filename} ({size_mb:.1f} MB)")
        return True

    except Exception as e:
        logger.error(f"Weight download failed: {e}")
        logger.info("Falling back to ImageNet-pretrained backbone")
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("AI Digital Forensics Engine — Weight Manager")
    print(f"Weights directory: {WEIGHTS_DIR}")
    print(f"Fine-tuned weights available: {weights_exist()}")
    print()
    print("To use custom weights, place your .pth file at:")
    print(f"  {get_weights_path()}")
