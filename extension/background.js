/**
 * AI Digital Forensics Engine — Background Service Worker
 *
 * Handles context menu integration for right-click image analysis.
 * Creates "Analyze with AI Forensics" option on images.
 */

// ─── Context Menu Setup ─────────────────────────────────────
chrome.runtime.onInstalled.addListener(() => {
    chrome.contextMenus.create({
        id: "analyze-image",
        title: "🔍 Analyze with AI Forensics",
        contexts: ["image"],
    });

    chrome.contextMenus.create({
        id: "analyze-link",
        title: "🔍 Analyze Media URL with AI Forensics",
        contexts: ["link"],
    });

    console.log("[AI Forensics] Context menus registered.");
});

// ─── Context Menu Click Handler ─────────────────────────────
chrome.contextMenus.onClicked.addListener((info, tab) => {
    let mediaUrl = null;
    let mediaType = "image";

    if (info.menuItemId === "analyze-image") {
        mediaUrl = info.srcUrl;
        mediaType = "image";
    } else if (info.menuItemId === "analyze-link") {
        mediaUrl = info.linkUrl;
        // Auto-detect type from URL
        const videoExtensions = [".mp4", ".webm", ".avi", ".mov", ".mkv"];
        if (videoExtensions.some((ext) => mediaUrl.toLowerCase().includes(ext))) {
            mediaType = "video";
        }
    }

    if (mediaUrl) {
        // Store URL and type for the popup to pick up
        chrome.storage.local.set(
            {
                analyzeUrl: mediaUrl,
                analyzeType: mediaType,
            },
            () => {
                // Open the popup
                chrome.action.openPopup().catch(() => {
                    // Fallback: if openPopup fails, the user can click the extension icon
                    console.log(
                        "[AI Forensics] URL stored. Click the extension icon to analyze."
                    );
                });
            }
        );

        console.log(`[AI Forensics] Queued ${mediaType} for analysis: ${mediaUrl}`);
    }
});

// ─── Message Handler (for future extensions) ────────────────
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.type === "ANALYZE_URL") {
        chrome.storage.local.set(
            {
                analyzeUrl: message.url,
                analyzeType: message.mediaType || "image",
            },
            () => {
                sendResponse({ success: true });
            }
        );
        return true; // Async response
    }

    if (message.type === "ANALYZE_MEDIA") {
        handleMediaAnalysis(message.url, message.mediaType, sendResponse);
        return true; // Keep message channel open for async response
    }
});

/**
 * Calls the AI Forensics Backend API
 */
async function handleMediaAnalysis(url, mediaType, sendResponse) {
    try {
        const API_BASE = "http://localhost:8000";
        const response = await fetch(`${API_BASE}/analyze`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url, media_type: mediaType }),
        });

        if (!response.ok) {
            throw new Error(`Server error ${response.status}`);
        }

        const data = await response.json();
        // If it's a list (batch), but was requested for a single media item, return the first result
        const report = Array.isArray(data) ? data[0] : data;

        sendResponse({ success: true, report });

    } catch (err) {
        console.error("[AI Forensics] Background analysis failed:", err);
        sendResponse({ success: false, error: err.message });
    }
}
