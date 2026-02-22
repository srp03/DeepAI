"""
Scraper utility for extracting media URLs from HTML pages.
"""

import logging
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

logger = logging.getLogger("forensics-scraper")

class MediaScraper:
    """Scrapes images and videos from a given URL."""

    def __init__(self, max_items: int = 15):
        self.max_items = max_items
        self.valid_img_ext = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        self.valid_vid_ext = {".mp4", ".webm", ".avi", ".mov", ".mkv"}

    def scrape(self, url: str) -> list:
        """
        Scrapes the URL for media tags.
        Returns a list of dicts: {"url": str, "type": "image"|"video"}
        """
        try:
            logger.info(f"Scraping page: {url}")
            headers = {"User-Agent": "Mozilla/5.0 (AI Digital Forensics Engine Page Scraper)"}
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            media_items = []

            # 1. Scrape Images
            for img in soup.find_all("img"):
                src = img.get("src")
                if not src:
                    continue
                
                full_url = urljoin(url, src)
                if self._is_valid_media(full_url, "image"):
                    media_items.append({"url": full_url, "type": "image"})
                
                if len(media_items) >= self.max_items:
                    break

            # 2. Scrape Videos
            if len(media_items) < self.max_items:
                for video in soup.find_all("video"):
                    src = video.get("src") or (video.find("source") and video.find("source").get("src"))
                    if not src:
                        continue
                    
                    full_url = urljoin(url, src)
                    if self._is_valid_media(full_url, "video"):
                        media_items.append({"url": full_url, "type": "video"})
                    
                    if len(media_items) >= self.max_items:
                        break

            logger.info(f"Found {len(media_items)} media items on {url}")
            return media_items

        except Exception as e:
            logger.error(f"Scraping failed for {url}: {e}")
            return []

    def _is_valid_media(self, url: str, media_type: str) -> bool:
        """Checks if URL is a likely valid media file."""
        parsed = urlparse(url)
        path = parsed.path.lower()
        
        # Ignore small icons/placeholders via common path names
        if any(x in path for x in ["/icon", "favicon", "/logo", "placeholder"]):
            return False

        if media_type == "image":
            return any(path.endswith(ext) for ext in self.valid_img_ext)
        else:
            return any(path.endswith(ext) for ext in self.valid_vid_ext)

def is_html_page(url: str) -> bool:
    """Heuristic to check if a URL is likely an HTML page."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        # Use HEAD request for speed
        response = requests.head(url, headers=headers, timeout=5, allow_redirects=True)
        content_type = response.headers.get("Content-Type", "").lower()
        return "text/html" in content_type
    except:
        # Fallback to extension check
        exts = [".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm"]
        return not any(url.lower().endswith(ext) for ext in exts)
