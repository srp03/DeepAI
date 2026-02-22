/**
 * AI Digital Forensics Engine — Extension Popup JS v2
 * Maps ensemble backend JSON to the consumer-grade UI.
 */

const API_BASE = "http://localhost:8000";

// ─── DOM References ────────────────────────────────────────
const urlInput = document.getElementById("media-url");
const typeBtns = document.querySelectorAll(".type-btn");
const analyzeBtn = document.getElementById("analyze-btn");
const statusBadge = document.getElementById("status-badge");

const inputSection = document.getElementById("input-section");
const loadingSection = document.getElementById("loading-section");
const loadingTitle = document.getElementById("loading-title");
const resultsSection = document.getElementById("results-section");
const errorSection = document.getElementById("error-section");

// Loading layer dots
const layerCnn = document.getElementById("layer-cnn");
const layerFft = document.getElementById("layer-fft");
const layerNoise = document.getElementById("layer-noise");

// Verdict card
const verdictCard = document.getElementById("verdict-card");
const verdictEmoji = document.getElementById("verdict-emoji");
const verdictHeadline = document.getElementById("verdict-headline");
const verdictConfidence = document.getElementById("verdict-confidence");
const riskBarFill = document.getElementById("risk-bar-fill");
const riskPct = document.getElementById("risk-pct");

// Result sections
const explanationList = document.getElementById("explanation-list");
const adviceBlock = document.getElementById("advice-block");
const adviceTitle = document.getElementById("advice-title");
const adviceList = document.getElementById("advice-list");

// Temporal block (video only)
const temporalBlock = document.getElementById("temporal-block");
const temporalScore = document.getElementById("temporal-score");
const temporalBarFill = document.getElementById("temporal-bar-fill");

// Tech details
const techCnnModel = document.getElementById("tech-cnn-model");
const techMode = document.getElementById("tech-mode");
const techResolution = document.getElementById("tech-resolution");
const techCnnScore = document.getElementById("tech-cnn-score");
const techFftScore = document.getElementById("tech-fft-score");
const techNoiseScore = document.getElementById("tech-noise-score");
const techEnsembleScore = document.getElementById("tech-ensemble-score");
const techFaces = document.getElementById("tech-faces");
const techDisclaimer = document.getElementById("tech-disclaimer");

// Error section
const errorMessage = document.getElementById("error-message");

// ─── State ────────────────────────────────────────────────
let selectedType = "image";
let loadingStepsTimer = null;

// ─── Type Selector ────────────────────────────────────────
typeBtns.forEach(btn => {
    btn.addEventListener("click", () => {
        typeBtns.forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        selectedType = btn.dataset.type;
    });
});

// ─── Context Menu Prefill ─────────────────────────────────
if (chrome?.storage?.local) {
    chrome.storage.local.get(["analyzeUrl", "analyzeType"], (data) => {
        if (data.analyzeUrl) {
            urlInput.value = data.analyzeUrl;
            if (data.analyzeType) {
                typeBtns.forEach(b => {
                    b.classList.toggle("active", b.dataset.type === data.analyzeType);
                });
                selectedType = data.analyzeType;
            }
            chrome.storage.local.remove(["analyzeUrl", "analyzeType"]);
        }
    });
}

// ─── Analyze Button ───────────────────────────────────────
analyzeBtn.addEventListener("click", startAnalysis);
urlInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") startAnalysis();
});

document.getElementById("retry-btn").addEventListener("click", resetUI);
document.getElementById("error-retry-btn").addEventListener("click", resetUI);

// ─── Analysis Flow ────────────────────────────────────────
async function startAnalysis() {
    const url = urlInput.value.trim();
    if (!url) {
        urlInput.focus();
        urlInput.style.outline = "2px solid #EF4444";
        setTimeout(() => urlInput.style.outline = "", 1200);
        return;
    }

    showLoading();
    animateLoadingLayers();

    try {
        const response = await fetch(`${API_BASE}/analyze`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url, media_type: selectedType }),
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || `Server error ${response.status}`);
        }

        const reports = await response.json();
        clearLoadingSteps();

        if (Array.isArray(reports)) {
            if (reports.length === 1) {
                showResults(reports[0]);
            } else {
                showMultiResults(reports);
            }
        } else {
            showResults(reports);
        }

    } catch (err) {
        clearLoadingSteps();
        showError(err.message || "Could not connect to the forensics engine.");
    }
}

// ─── Render Multi-Results ─────────────────────────────────
const resultsListSection = document.getElementById("results-list-section");
const resultsListContainer = document.getElementById("results-list-container");

function showMultiResults(reports) {
    loadingSection.style.display = "none";
    resultsSection.style.display = "flex";

    // Hide single result details initially, show list
    verdictCard.style.display = "none";
    document.querySelectorAll(".section-block").forEach(el => el.style.display = "none");
    resultsListSection.style.display = "block";
    resultsListContainer.innerHTML = "";

    reports.forEach(report => {
        const card = document.createElement("div");
        card.className = "media-card";

        const risk = (report.risk_level || "Low").toLowerCase();

        card.innerHTML = `
            <img class="media-card-thumb" src="${report.source_url}" onerror="this.src='icons/icon128.jpg'">
            <div class="media-card-info">
                <div class="media-card-verdict">${report.verdict}</div>
                <div class="media-card-risk ${risk}">${report.risk_level} Risk (${report.manipulation_risk_percentage}%)</div>
                <div class="media-card-url">${report.source_url}</div>
            </div>
        `;

        card.onclick = () => {
            // Drill down into single result
            resultsListSection.style.display = "none";
            verdictCard.style.display = "block";
            document.querySelectorAll(".section-block").forEach(el => el.style.display = "block");
            showResults(report);

            // Add a back button if not present
            if (!document.getElementById("back-to-list")) {
                const backBtn = document.createElement("button");
                backBtn.id = "back-to-list";
                backBtn.className = "retry-btn";
                backBtn.style.margin = "0 18px 18px";
                backBtn.innerText = "← Back to List";
                backBtn.onclick = () => {
                    resultsSection.querySelectorAll(".section-block, .verdict-card").forEach(el => el.style.display = "none");
                    resultsListSection.style.display = "block";
                    backBtn.remove();
                };
                resultsSection.insertBefore(backBtn, document.querySelector(".tech-details"));
            }
        };

        resultsListContainer.appendChild(card);
    });

    setStatusBadge("done-fake", `Found ${reports.length} Media items`);
}

// ─── Loading Animation ────────────────────────────────────
function showLoading() {
    inputSection.style.display = "none";
    loadingSection.style.display = "flex";
    resultsSection.style.display = "none";
    errorSection.style.display = "none";
    setStatusBadge("running", "Analyzing...");
    resetDots();
}

function animateLoadingLayers() {
    const steps = [
        { el: layerCnn, label: "Running CNN Face Analysis...", delay: 0 },
        { el: layerFft, label: "Scanning Frequency Domain...", delay: 1800 },
        { el: layerNoise, label: "Checking Noise Patterns...", delay: 3400 },
    ];

    steps.forEach(({ el, label, delay }, i) => {
        const dot = el.querySelector(".layer-dot");

        // Activate this layer
        const t1 = setTimeout(() => {
            dot.className = "layer-dot dot-running";
            loadingTitle.textContent = label;
            // Mark previous as done
            if (i > 0) {
                const prevDot = steps[i - 1].el.querySelector(".layer-dot");
                prevDot.className = "layer-dot dot-done";
            }
        }, delay);

        // Mark last one done after a pause
        if (i === steps.length - 1) {
            const t2 = setTimeout(() => {
                dot.className = "layer-dot dot-done";
                loadingTitle.textContent = "Building Forensic Report...";
            }, delay + 1600);
            loadingStepsTimer = t2;
        }

        loadingStepsTimer = t1;
    });
}

function clearLoadingSteps() {
    clearTimeout(loadingStepsTimer);
}

function resetDots() {
    [layerCnn, layerFft, layerNoise].forEach(el => {
        el.querySelector(".layer-dot").className = "layer-dot dot-waiting";
    });
    loadingTitle.textContent = "Initializing Analysis...";
}

// ─── Render Results ───────────────────────────────────────
function showResults(report) {
    loadingSection.style.display = "none";
    resultsSection.style.display = "flex";

    const score = report.manipulation_risk_percentage || 0;
    const risk = (report.risk_level || "").toLowerCase();
    const verdict = report.verdict || "Unknown";
    const confidence = report.confidence_level || "—";
    const explanations = report.explanation_points || [];
    const advice = report.user_advice || [];
    const tech = report.technical_summary || {};

    // ── Verdict Card state ──
    let cardClass = "uncertain", emoji = "⚠️", headline = verdict;

    if (risk === "high") {
        cardClass = "fake";
        emoji = "🚨";
    } else if (risk === "low") {
        cardClass = "real";
        emoji = "✅";
    } else {
        cardClass = "uncertain";
        emoji = "⚠️";
    }

    verdictCard.className = `verdict-card ${cardClass}`;
    verdictEmoji.textContent = emoji;
    verdictHeadline.textContent = headline;
    verdictConfidence.textContent = `Confidence: ${confidence}`;

    // Animate risk bar
    riskPct.textContent = "0%";
    riskBarFill.style.width = "0%";
    setTimeout(() => {
        riskBarFill.style.width = `${score}%`;
        animateNumber(riskPct, 0, score, 1200, v => `${v}%`);
    }, 120);

    // ── Status badge ──
    if (risk === "high") setStatusBadge("done-fake", "Likely Fake");
    else if (risk === "low") setStatusBadge("done-real", "Likely Real");
    else setStatusBadge("done-fake", "Uncertain");

    // ── Explanation bullets ──
    explanationList.innerHTML = "";
    explanations.forEach(pt => {
        const li = document.createElement("li");
        li.textContent = pt;
        explanationList.appendChild(li);
    });

    // ── Advice block ──
    adviceBlock.className = `section-block advice-block ${cardClass}`;
    adviceTitle.textContent = risk === "high"
        ? "🚨 What You Should Do"
        : risk === "low"
            ? "✅ What You Should Do"
            : "⚠️ What You Should Do";

    adviceList.innerHTML = "";
    advice.forEach(a => {
        const li = document.createElement("li");
        li.textContent = a;
        adviceList.appendChild(li);
    });

    // ── Temporal block (video) ──
    if (report.media_type === "video" && report.temporal_instability_index !== undefined) {
        temporalBlock.style.display = "block";
        const ti = report.temporal_instability_index;
        const pct = Math.min(100, Math.round(ti * 1000));
        temporalScore.textContent = ti.toFixed(6);
        setTimeout(() => {
            temporalBarFill.style.width = `${pct}%`;
        }, 200);
    } else {
        temporalBlock.style.display = "none";
    }

    // ── Technical details ──
    techCnnModel.textContent = tech.cnn_model || "EfficientNet-B4";
    techMode.textContent = tech.analysis_mode || "—";
    techResolution.textContent = tech.input_resolution || "299×299";
    techCnnScore.textContent = tech.cnn_score !== undefined ? `${(tech.cnn_score * 100).toFixed(1)}%` : "—";
    techFftScore.textContent = tech.frequency_score !== undefined ? `${(tech.frequency_score * 100).toFixed(1)}%` : "—";
    techNoiseScore.textContent = tech.noise_score !== undefined ? `${(tech.noise_score * 100).toFixed(1)}%` : "—";
    techEnsembleScore.textContent = tech.ensemble_score !== undefined ? `${(tech.ensemble_score * 100).toFixed(1)}%` : "—";
    techFaces.textContent = tech.faces_detected !== undefined ? tech.faces_detected : "—";
    techDisclaimer.textContent = report.disclaimer || "AI-assisted analysis. Not a legal determination.";
}

// ─── Scanned Results (Automatic Extraction) ───────────────
function loadScannedResults() {
    chrome.storage.local.get(['scannedResults'], (data) => {
        const results = data.scannedResults || [];
        if (results.length > 0) {
            // For now, let's just show the latest scanned result if the user opens the popup
            // In a full implementation, we'd have a list they can click.
            const latest = results[results.length - 1];
            showResults(latest.report);
        }
    });
}

// Initial load check
if (chrome?.storage?.local) {
    chrome.storage.local.get(["analyzeUrl"], (data) => {
        if (!data.analyzeUrl) {
            loadScannedResults();
        }
    });
}

// ─── Error State ──────────────────────────────────────────
function showError(message) {
    loadingSection.style.display = "none";
    resultsSection.style.display = "none";
    errorSection.style.display = "flex";
    errorMessage.textContent = message;
    setStatusBadge("", "Error");
}

// ─── Reset UI ─────────────────────────────────────────────
function resetUI() {
    inputSection.style.display = "flex";
    loadingSection.style.display = "none";
    resultsSection.style.display = "none";
    errorSection.style.display = "none";
    temporalBlock.style.display = "none";
    setStatusBadge("", "Ready");
    riskBarFill.style.width = "0%";
    riskPct.textContent = "0%";
    resetDots();
}

// ─── Helpers ──────────────────────────────────────────────
function setStatusBadge(cls, text) {
    statusBadge.className = "header-badge" + (cls ? ` ${cls}` : "");
    statusBadge.textContent = text;
}

function animateNumber(el, from, to, duration, format) {
    const start = performance.now();
    function update(now) {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // ease-out-cubic
        const val = Math.round(from + (to - from) * eased);
        el.textContent = format(val);
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}
