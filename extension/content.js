/**
 * AI Digital Forensics Engine — Content Script
 * Handles automatic media extraction and UI overlays.
 */

console.log("[AI Forensics] Content script active.");

const SCANNED_MEDIA = new Map();
const MIN_SIZE = 100;
const MAX_SCAN_LIMIT = 20;

// ─── Initialization ──────────────────────────────────────────
function init() {
    scanPage();
    setupMutationObserver();
}

// ─── Scraper ──────────────────────────────────────────────────
function scanPage() {
    const images = Array.from(document.querySelectorAll('img'));
    const videos = Array.from(document.querySelectorAll('video'));

    const allMedia = [...images, ...videos];
    let count = 0;

    allMedia.forEach(el => {
        if (count >= MAX_SCAN_LIMIT) return;
        if (isValidMedia(el)) {
            attachScanButton(el);
            count++;
        }
    });
}

function isValidMedia(el) {
    // Basic heuristics to ignore icons/placeholders
    const rect = el.getBoundingClientRect();
    if (rect.width < MIN_SIZE || rect.height < MIN_SIZE) return false;

    const src = el.tagName === 'IMG' ? el.src : el.currentSrc || el.src;
    if (!src || src.startsWith('data:') || src.startsWith('blob:')) return false;

    // Avoid duplicate buttons
    if (el.dataset.aiForensicsAttached) return false;

    return true;
}

// ─── Dynamic Content ────────────────────────────────────────
function setupMutationObserver() {
    const observer = new MutationObserver((mutations) => {
        let needsScan = false;
        mutations.forEach(m => {
            if (m.addedNodes.length > 0) needsScan = true;
        });
        if (needsScan) scanPage();
    });

    observer.observe(document.body, { childList: true, subtree: true });
}

// ─── UI Overlays ─────────────────────────────────────────────
function attachScanButton(el) {
    el.dataset.aiForensicsAttached = "true";

    const container = document.createElement('div');
    container.className = 'ai-forensics-container';

    const btn = document.createElement('button');
    btn.className = 'ai-forensics-btn';
    btn.innerHTML = '🔍 Analyze';

    // Position relatively to element
    const updatePosition = () => {
        const rect = el.getBoundingClientRect();
        btn.style.top = `${rect.top + window.scrollY + 10}px`;
        btn.style.left = `${rect.left + window.scrollX + 10}px`;
    };

    updatePosition();
    window.addEventListener('scroll', updatePosition);
    window.addEventListener('resize', updatePosition);

    btn.onclick = (e) => {
        e.preventDefault();
        e.stopPropagation();
        startAnalysis(el, btn);
    };

    // Show button on hover
    el.addEventListener('mouseenter', () => btn.classList.add('show'));
    // Keep it show when button is hovered
    btn.addEventListener('mouseenter', () => btn.classList.add('show'));

    el.addEventListener('mouseleave', (e) => {
        if (!btn.contains(e.relatedTarget)) btn.classList.remove('show');
    });
    btn.addEventListener('mouseleave', (e) => {
        if (!el.contains(e.relatedTarget)) btn.classList.remove('show');
    });

    document.body.appendChild(btn);
}

// ─── Analysis Integration ────────────────────────────────────
async function startAnalysis(el, btn) {
    const mediaUrl = el.tagName === 'IMG' ? el.src : el.currentSrc || el.src;
    const mediaType = el.tagName === 'IMG' ? 'image' : 'video';

    btn.innerHTML = '<span class="ai-forensics-loader"></span> Analysing...';
    btn.disabled = true;

    chrome.runtime.sendMessage({
        type: "ANALYZE_MEDIA",
        url: mediaUrl,
        mediaType: mediaType
    }, (response) => {
        if (response && response.success) {
            renderResults(el, btn, response.report);
        } else {
            btn.innerHTML = '❌ Failed';
            setTimeout(() => {
                btn.innerHTML = '🔍 Analyze';
                btn.disabled = false;
            }, 3000);
        }
    });
}

function renderResults(el, btn, report) {
    // Remove button
    btn.remove();

    const rect = el.getBoundingClientRect();
    const risk = report.risk_level.toLowerCase();

    // 1. Add Badge
    const badge = document.createElement('div');
    badge.className = `ai-forensics-badge ${risk}`;
    badge.innerText = `${report.verdict} (${report.manipulation_risk_percentage}%)`;
    badge.style.top = `${rect.top + window.scrollY + 10}px`;
    badge.style.left = `${rect.left + window.scrollX + 10}px`;
    document.body.appendChild(badge);

    // 2. Highlight regions (Faces)
    if (report.regions && report.regions.length > 0) {
        report.regions.forEach(box => {
            const [x1, y1, x2, y2] = box;
            // The boxes from backend are in absolute image coordinates.
            // We need to scale them to the rendered element size.
            const naturalWidth = el.naturalWidth || el.videoWidth;
            const naturalHeight = el.naturalHeight || el.videoHeight;

            const scaleX = rect.width / naturalWidth;
            const scaleY = rect.height / naturalHeight;

            const region = document.createElement('div');
            region.className = 'ai-forensics-region';
            region.style.width = `${(x2 - x1) * scaleX}px`;
            region.style.height = `${(y2 - y1) * scaleY}px`;
            region.style.left = `${rect.left + window.scrollX + (x1 * scaleX)}px`;
            region.style.top = `${rect.top + window.scrollY + (y1 * scaleY)}px`;

            document.body.appendChild(region);

            // Auto-hide regions after some time or on click
            setTimeout(() => region.remove(), 10000);
        });
    }

    // Update storage for extension popup to see
    chrome.storage.local.get(['scannedResults'], (data) => {
        const results = data.scannedResults || [];
        results.push({
            url: report.source_url,
            report: report
        });
        chrome.storage.local.set({ scannedResults: results });
    });
}

init();
