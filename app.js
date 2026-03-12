/**
 * Super Lung Change Tracker
 * AI-Powered Chest X-Ray Analysis Application
 * Mint Leaf Glassmorphism Edition
 */

// ==========================================
// State Management
// ==========================================
const state = {
    beforeImage: null,
    afterImage: null,
    isAnalyzing: false,
    analysisResults: null,
    currentViewMode: 'side',
    currentScreen: 'landing' // landing, upload, processing, results
};

// ==========================================
// DOM Elements
// ==========================================
const elements = {
    // Screens
    landingSection: document.getElementById('landingSection'),
    uploadSection: document.getElementById('uploadSection'),
    progressSection: document.getElementById('progressSection'),
    resultsSection: document.getElementById('resultsSection'),

    // Upload elements
    beforeZone: document.getElementById('beforeZone'),
    afterZone: document.getElementById('afterZone'),
    beforeInput: document.getElementById('beforeInput'),
    afterInput: document.getElementById('afterInput'),
    beforePlaceholder: document.getElementById('beforePlaceholder'),
    afterPlaceholder: document.getElementById('afterPlaceholder'),
    beforePreview: document.getElementById('beforePreview'),
    afterPreview: document.getElementById('afterPreview'),
    beforeImage: document.getElementById('beforeImage'),
    afterImage: document.getElementById('afterImage'),
    analyzeBtn: document.getElementById('analyzeBtn'),
    resetBtn: document.getElementById('resetBtn'),
    logoBtn: document.getElementById('logoBtn'),

    // Progress
    analysisProgress: document.getElementById('analysisProgress'),
    progressPercent: document.getElementById('progressPercent'),

    // Assessment
    assessmentCard: document.getElementById('assessmentCard'),
    assessmentBadge: document.getElementById('assessmentBadge'),
    assessmentTitle: document.getElementById('assessmentTitle'),
    assessmentDesc: document.getElementById('assessmentDesc'),
    assessmentIconWrap: document.getElementById('assessmentIconWrap'),
    assessmentSvg: document.getElementById('assessmentSvg'),
    confidenceValue: document.getElementById('confidenceValue'),
    confidenceFill: document.getElementById('confidenceFill'),

    // Comparison
    comparisonViewer: document.getElementById('comparisonViewer'),
    sideBeforeImg: document.getElementById('sideBeforeImg'),
    sideAfterImg: document.getElementById('sideAfterImg'),
    overlayBeforeImg: document.getElementById('overlayBeforeImg'),
    overlayAfterImg: document.getElementById('overlayAfterImg'),
    overlaySlider: document.getElementById('overlaySlider'),
    heatmapBaseImg: document.getElementById('heatmapBaseImg'),
    heatmapCanvas: document.getElementById('heatmapCanvas'),

    // Metrics
    leftLungValue: document.getElementById('leftLungValue'),
    leftLungStatus: document.getElementById('leftLungStatus'),
    leftLungBase: document.getElementById('leftLungBase'),
    leftLungFill: document.getElementById('leftLungFill'),
    rightLungValue: document.getElementById('rightLungValue'),
    rightLungStatus: document.getElementById('rightLungStatus'),
    rightLungBase: document.getElementById('rightLungBase'),
    rightLungFill: document.getElementById('rightLungFill'),
    opacityValue: document.getElementById('opacityValue'),
    opacityStatus: document.getElementById('opacityStatus'),
    opacityBase: document.getElementById('opacityBase'),
    opacityFill: document.getElementById('opacityFill'),
    noduleValue: document.getElementById('noduleValue'),
    noduleStatus: document.getElementById('noduleStatus'),
    noduleBase: document.getElementById('noduleBase'),
    noduleFill: document.getElementById('noduleFill'),

    // Report
    reportSummary: document.getElementById('reportSummary'),
    findingsList: document.getElementById('findingsList'),
    reportRecommendations: document.getElementById('reportRecommendations'),
    exportBtn: document.getElementById('exportBtn')
};

// ==========================================
// Screen Management
// ==========================================
function showScreen(screenName) {
    state.currentScreen = screenName;
    const sections = [elements.landingSection, elements.uploadSection, elements.progressSection, elements.resultsSection];
    sections.forEach(s => { if (s) s.hidden = true; });

    switch (screenName) {
        case 'landing':
            elements.landingSection.hidden = false;
            // Auto-transition to upload after 2.5s
            setTimeout(() => {
                if (state.currentScreen === 'landing') {
                    showScreen('upload');
                }
            }, 2500);
            break;
        case 'upload':
            elements.uploadSection.hidden = false;
            elements.uploadSection.classList.add('animate-fade-in');
            break;
        case 'processing':
            elements.progressSection.hidden = false;
            break;
        case 'results':
            elements.resultsSection.hidden = false;
            elements.resultsSection.classList.add('animate-fade-in-zoom');
            break;
    }
}

// ==========================================
// Initialization
// ==========================================
function init() {
    initTheme();
    setupUploadZones();
    setupButtons();
    setupComparisonControls();
    setupOverlaySlider();
    showScreen('landing');
}

// ==========================================
// Upload Zone Setup
// ==========================================
function setupUploadZones() {
    setupDropZone(elements.beforeZone, elements.beforeInput, 'before');
    setupDropZone(elements.afterZone, elements.afterInput, 'after');
}

function setupDropZone(zone, input, type) {
    if (!zone || !input) return;

    zone.addEventListener('click', (e) => {
        if (e.target.closest('.remove-btn')) return;
        if (!state[type + 'Image']) {
            input.click();
        }
    });

    input.addEventListener('change', () => {
        if (input.files[0]) handleFile(input.files[0], type);
    });

    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.style.borderColor = 'rgba(5,150,105,0.7)';
        zone.style.background = 'rgba(0,0,0,0.05)';
    });

    zone.addEventListener('dragleave', () => {
        zone.style.borderColor = '';
        zone.style.background = '';
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.style.borderColor = '';
        zone.style.background = '';
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            handleFile(file, type);
        }
    });

    // Remove button
    const removeBtn = zone.querySelector('.remove-btn');
    if (removeBtn) {
        removeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            removeImage(type);
        });
    }
}

function handleFile(file, type) {
    if (!file.type.startsWith('image/')) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        const dataUrl = e.target.result;
        state[type + 'Image'] = dataUrl;

        const preview = elements[type + 'Preview'];
        const placeholder = elements[type + 'Placeholder'];
        const img = elements[type + 'Image'];
        const zone = elements[type + 'Zone'];

        img.src = dataUrl;
        preview.hidden = false;
        placeholder.hidden = true;
        zone.classList.add('has-image');

        updateAnalyzeButton();
    };
    reader.readAsDataURL(file);
}

function removeImage(type) {
    state[type + 'Image'] = null;

    const preview = elements[type + 'Preview'];
    const placeholder = elements[type + 'Placeholder'];
    const img = elements[type + 'Image'];
    const zone = elements[type + 'Zone'];
    const input = elements[type + 'Input'];

    img.src = '';
    preview.hidden = true;
    placeholder.hidden = false;
    zone.classList.remove('has-image');
    if (input) input.value = '';

    updateAnalyzeButton();
}

function updateAnalyzeButton() {
    elements.analyzeBtn.disabled = !(state.beforeImage && state.afterImage);
}

// ==========================================
// Button Setup
// ==========================================
function setupButtons() {
    elements.analyzeBtn.addEventListener('click', startAnalysis);
    elements.resetBtn.addEventListener('click', resetApplication);
    elements.exportBtn.addEventListener('click', exportReport);
    if (elements.logoBtn) {
        elements.logoBtn.addEventListener('click', () => {
            resetApplication();
        });
    }
}

// ==========================================
// Analysis Engine
// ==========================================
async function startAnalysis() {
    if (state.isAnalyzing || !state.beforeImage || !state.afterImage) return;
    state.isAnalyzing = true;

    showScreen('processing');

    // Reset progress UI
    const steps = document.querySelectorAll('.progress-step');
    steps.forEach(s => { s.classList.remove('active', 'completed'); });
    elements.analysisProgress.style.width = '0%';
    elements.progressPercent.textContent = '0%';

    // Animate steps while waiting for API
    const stepAnimation = animateSteps();

    try {
        const results = await performAnalysis();
        state.analysisResults = results;

        // Finish progress animation
        await stepAnimation;
        await finishSteps();

        // Show results
        displayResults(results);
        showScreen('results');
    } catch (error) {
        console.error('Analysis failed:', error);
        alert('Analysis failed: ' + error.message);
        showScreen('upload');
    }

    state.isAnalyzing = false;
}

function animateSteps() {
    return new Promise((resolve) => {
        let step = 0;
        const steps = document.querySelectorAll('.progress-step');
        const totalSteps = steps.length;

        const interval = setInterval(() => {
            if (step < totalSteps) {
                // Mark previous as completed
                if (step > 0) steps[step - 1].classList.replace('active', 'completed');
                // Set current as active
                steps[step].classList.add('active');
                const progress = Math.min(((step + 1) / totalSteps) * 80, 80);
                elements.analysisProgress.style.width = progress + '%';
                elements.progressPercent.textContent = Math.round(progress) + '%';
                step++;
            } else {
                clearInterval(interval);
                resolve();
            }
        }, 800);
    });
}

async function finishSteps() {
    const steps = document.querySelectorAll('.progress-step');
    steps.forEach(s => {
        s.classList.remove('active');
        s.classList.add('completed');
    });
    elements.analysisProgress.style.width = '100%';
    elements.progressPercent.textContent = '100%';
    await delay(500);
}

async function performAnalysis() {
    const formData = new FormData();
    formData.append('before', dataURLtoBlob(state.beforeImage), 'before.jpg');
    formData.append('after', dataURLtoBlob(state.afterImage), 'after.jpg');

    const response = await fetch('/analyze', {
        method: 'POST',
        body: formData,
    });

    if (!response.ok) {
        const err = await response.json().catch(() => ({ detail: 'Unknown error' }));
        throw new Error(err.detail || 'Server error');
    }

    return await response.json();
}

function dataURLtoBlob(dataURL) {
    const parts = dataURL.split(',');
    const mime = parts[0].match(/:(.*?);/)[1];
    const b64 = atob(parts[1]);
    const arr = new Uint8Array(b64.length);
    for (let i = 0; i < b64.length; i++) arr[i] = b64.charCodeAt(i);
    return new Blob([arr], { type: mime });
}

// ==========================================
// Display Results
// ==========================================
function displayResults(results) {
    updateAssessmentCard(results);
    updateComparisonViewer();
    updateMetrics(results);
    updateReport(results);
}

function updateAssessmentCard(results) {
    const assessment = results.assessment || 'stable';
    const confidence = results.confidence || 50;

    // Badge
    elements.assessmentBadge.textContent = assessment.toUpperCase();
    elements.assessmentBadge.className = 'assessment-badge';
    elements.assessmentCard.className = 'assessment-card';
    elements.assessmentIconWrap.className = 'assessment-icon-wrap';
    elements.confidenceFill.className = 'confidence-fill';

    if (assessment === 'worsening') {
        elements.assessmentBadge.classList.add('worsening');
        elements.assessmentCard.classList.add('worsening');
        elements.assessmentIconWrap.classList.add('worsening');
        elements.confidenceFill.classList.add('worsening');
        elements.assessmentTitle.textContent = 'Analysis Complete';
        elements.assessmentDesc.textContent = 'Progression of lung pathology detected. Clinical review recommended.';
        // Change icon to warning
        elements.assessmentSvg.innerHTML = `
            <circle cx="12" cy="12" r="10"/>
            <line x1="12" y1="8" x2="12" y2="12"/>
            <line x1="12" y1="16" x2="12.01" y2="16"/>
        `;
    } else if (assessment === 'improving') {
        elements.assessmentTitle.textContent = 'Analysis Complete';
        elements.assessmentDesc.textContent = 'Positive Response to Treatment Detected';
        elements.assessmentSvg.innerHTML = `
            <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
            <polyline points="22 4 12 14.01 9 11.01"/>
        `;
    } else {
        elements.assessmentBadge.classList.add('stable');
        elements.assessmentCard.classList.add('stable');
        elements.assessmentIconWrap.classList.add('stable');
        elements.confidenceFill.classList.add('stable');
        elements.assessmentTitle.textContent = 'Analysis Complete';
        elements.assessmentDesc.textContent = 'No significant interval change detected.';
        elements.assessmentSvg.innerHTML = `
            <circle cx="12" cy="12" r="10"/>
            <line x1="8" y1="12" x2="16" y2="12"/>
        `;
    }

    // Confidence
    elements.confidenceValue.textContent = confidence + '%';
    setTimeout(() => {
        elements.confidenceFill.style.width = confidence + '%';
    }, 100);
}

function updateComparisonViewer() {
    if (state.beforeImage) {
        elements.sideBeforeImg.src = state.beforeImage;
        elements.overlayBeforeImg.src = state.beforeImage;
        elements.heatmapBaseImg.src = state.beforeImage;
    }
    if (state.afterImage) {
        elements.sideAfterImg.src = state.afterImage;
        elements.overlayAfterImg.src = state.afterImage;
    }
    generateHeatmap();
}

function updateMetrics(results) {
    const metrics = results.metrics || {};

    // Left Lung
    const ll = metrics.leftLung || { value: 0, status: 'stable' };
    const llVal = ll.value || 0;
    elements.leftLungValue.textContent = (llVal >= 0 ? '+' : '') + llVal + '%';
    elements.leftLungStatus.textContent = capitalizeFirst(ll.status);
    elements.leftLungValue.className = 'metric-value' + (ll.status === 'worsening' ? ' worsening' : ll.status === 'stable' ? ' stable' : '');
    updateMetricBar(elements.leftLungBase, elements.leftLungFill, llVal, ll.status);

    // Right Lung
    const rl = metrics.rightLung || { value: 0, status: 'stable' };
    const rlVal = rl.value || 0;
    elements.rightLungValue.textContent = (rlVal >= 0 ? '+' : '') + rlVal + '%';
    elements.rightLungStatus.textContent = capitalizeFirst(rl.status);
    elements.rightLungValue.className = 'metric-value' + (rl.status === 'worsening' ? ' worsening' : rl.status === 'stable' ? ' stable' : '');
    updateMetricBar(elements.rightLungBase, elements.rightLungFill, rlVal, rl.status);

    // Opacity
    const op = metrics.opacity || { value: 0, status: 'stable' };
    const opVal = op.value || 0;
    elements.opacityValue.textContent = (opVal >= 0 ? '+' : '') + opVal + '%';
    elements.opacityStatus.textContent = op.status === 'improving' ? 'Clearing' : capitalizeFirst(op.status);
    elements.opacityValue.className = 'metric-value' + (op.status === 'worsening' ? ' worsening' : op.status === 'stable' ? ' stable' : '');
    updateMetricBar(elements.opacityBase, elements.opacityFill, Math.abs(opVal), op.status);

    // Nodule
    const nd = metrics.nodule || { value: 'Stable', status: 'stable' };
    elements.noduleValue.textContent = nd.value;
    elements.noduleStatus.textContent = nd.status === 'stable' ? 'No Change' : 'Activity Changed';
    elements.noduleValue.className = 'metric-value' + (nd.status === 'worsening' ? ' worsening' : ' stable');
    updateMetricBar(elements.noduleBase, elements.noduleFill, nd.status === 'worsening' ? 15 : 0, nd.status);
}

function updateMetricBar(baseEl, fillEl, value, status) {
    const absVal = Math.min(Math.abs(value), 50);
    const baseWidth = Math.max(30, 60 - absVal);
    setTimeout(() => {
        baseEl.style.width = baseWidth + '%';
        fillEl.style.width = absVal + '%';
        fillEl.className = 'metric-fill-change' + (status === 'worsening' ? ' worsening' : '');
    }, 200);
}

function updateReport(results) {
    // Summary
    elements.reportSummary.textContent = results.summary || 'No summary available.';

    // Findings
    const findings = results.findings || [];
    elements.findingsList.innerHTML = '';
    findings.forEach(f => {
        const li = document.createElement('li');
        li.className = 'finding-item';

        const statusClass = f.status === 'improving' ? '' : f.status === 'worsening' ? ' worsening' : ' stable';
        const iconSvg = f.status === 'worsening'
            ? `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6 9 12 15 18 9"/></svg>`
            : f.status === 'improving'
                ? `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="18 15 12 9 6 15"/></svg>`
                : `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"/></svg>`;

        li.innerHTML = `
            <span class="finding-icon${statusClass}">${iconSvg}</span>
            <span>${f.text}</span>
        `;
        elements.findingsList.appendChild(li);
    });

    // Recommendations
    elements.reportRecommendations.textContent = results.recommendations || 'No recommendations available.';
}

// ==========================================
// Heatmap Generation
// ==========================================
function generateHeatmap() {
    if (!state.beforeImage || !state.afterImage) return;

    const canvas = elements.heatmapCanvas;
    const ctx = canvas.getContext('2d');

    const imgBefore = new Image();
    const imgAfter = new Image();

    imgBefore.onload = () => {
        imgAfter.onload = () => {
            const w = 400, h = 400;
            canvas.width = w;
            canvas.height = h;

            // Draw before image
            const tempCanvas1 = document.createElement('canvas');
            tempCanvas1.width = w; tempCanvas1.height = h;
            const ctx1 = tempCanvas1.getContext('2d');
            ctx1.drawImage(imgBefore, 0, 0, w, h);
            const data1 = ctx1.getImageData(0, 0, w, h);

            // Draw after image
            const tempCanvas2 = document.createElement('canvas');
            tempCanvas2.width = w; tempCanvas2.height = h;
            const ctx2 = tempCanvas2.getContext('2d');
            ctx2.drawImage(imgAfter, 0, 0, w, h);
            const data2 = ctx2.getImageData(0, 0, w, h);

            // Compute absolute difference as heatmap
            const output = ctx.createImageData(w, h);
            for (let i = 0; i < data1.data.length; i += 4) {
                const diff = Math.abs(
                    (data1.data[i] + data1.data[i + 1] + data1.data[i + 2]) / 3 -
                    (data2.data[i] + data2.data[i + 1] + data2.data[i + 2]) / 3
                );
                const intensity = Math.min(diff * 3, 255);

                // Map intensity to color gradient: blue → green → yellow → red
                if (intensity < 64) {
                    output.data[i] = 0;
                    output.data[i + 1] = 0;
                    output.data[i + 2] = intensity * 4;
                } else if (intensity < 128) {
                    output.data[i] = 0;
                    output.data[i + 1] = (intensity - 64) * 4;
                    output.data[i + 2] = 255 - (intensity - 64) * 4;
                } else if (intensity < 192) {
                    output.data[i] = (intensity - 128) * 4;
                    output.data[i + 1] = 255;
                    output.data[i + 2] = 0;
                } else {
                    output.data[i] = 255;
                    output.data[i + 1] = 255 - (intensity - 192) * 4;
                    output.data[i + 2] = 0;
                }
                output.data[i + 3] = Math.min(intensity + 30, 180);
            }
            ctx.putImageData(output, 0, 0);
        };
        imgAfter.src = state.afterImage;
    };
    imgBefore.src = state.beforeImage;
}

// ==========================================
// Comparison Controls
// ==========================================
function setupComparisonControls() {
    const buttons = document.querySelectorAll('.toggle-btn');
    buttons.forEach(btn => {
        btn.addEventListener('click', () => {
            const mode = btn.dataset.mode;
            if (!mode) return;

            // Toggle active button
            buttons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            // Toggle view mode
            const views = document.querySelectorAll('.view-mode');
            views.forEach(v => v.classList.remove('active'));

            const viewEl = document.getElementById(mode + 'View');
            if (viewEl) viewEl.classList.add('active');

            state.currentViewMode = mode;
        });
    });
}

// ==========================================
// Overlay Slider
// ==========================================
function setupOverlaySlider() {
    const slider = elements.overlaySlider;
    if (!slider) return;
    const container = slider.parentElement;

    let isDragging = false;

    function updateSliderPosition(clientX) {
        const rect = container.getBoundingClientRect();
        let x = clientX - rect.left;
        x = Math.max(0, Math.min(x, rect.width));
        const percent = (x / rect.width) * 100;
        slider.style.left = percent + '%';
        elements.overlayBeforeImg.style.clipPath = `inset(0 ${100 - percent}% 0 0)`;
    }

    slider.addEventListener('mousedown', () => isDragging = true);
    document.addEventListener('mouseup', () => isDragging = false);
    document.addEventListener('mousemove', (e) => {
        if (isDragging) {
            e.preventDefault();
            updateSliderPosition(e.clientX);
        }
    });

    // Touch
    slider.addEventListener('touchstart', () => isDragging = true);
    document.addEventListener('touchend', () => isDragging = false);
    document.addEventListener('touchmove', (e) => {
        if (isDragging) {
            updateSliderPosition(e.touches[0].clientX);
        }
    });

    // Click on container
    container.addEventListener('click', (e) => {
        updateSliderPosition(e.clientX);
    });
}

// ==========================================
// Reset & Export
// ==========================================
function resetApplication() {
    state.beforeImage = null;
    state.afterImage = null;
    state.analysisResults = null;
    state.isAnalyzing = false;

    // Reset uploads
    ['before', 'after'].forEach(type => {
        const preview = elements[type + 'Preview'];
        const placeholder = elements[type + 'Placeholder'];
        const img = elements[type + 'Image'];
        const zone = elements[type + 'Zone'];
        const input = elements[type + 'Input'];

        if (img) img.src = '';
        if (preview) preview.hidden = true;
        if (placeholder) placeholder.hidden = false;
        if (zone) zone.classList.remove('has-image');
        if (input) input.value = '';
    });

    updateAnalyzeButton();

    // Reset progress
    const steps = document.querySelectorAll('.progress-step');
    steps.forEach(s => { s.classList.remove('active', 'completed'); });
    elements.analysisProgress.style.width = '0%';
    elements.progressPercent.textContent = '0%';

    // Reset confidence
    elements.confidenceFill.style.width = '0%';

    // Reset view mode
    const views = document.querySelectorAll('.view-mode');
    views.forEach(v => v.classList.remove('active'));
    const sideView = document.getElementById('sideView');
    if (sideView) sideView.classList.add('active');
    const toggleBtns = document.querySelectorAll('.toggle-btn');
    toggleBtns.forEach(b => b.classList.remove('active'));
    const sideBtn = document.querySelector('[data-mode="side"]');
    if (sideBtn) sideBtn.classList.add('active');

    showScreen('upload');
}

function exportReport() {
    const results = state.analysisResults;
    if (!results) return;

    const now = new Date();
    const dateStr = now.toLocaleDateString() + ' ' + now.toLocaleTimeString();
    const assessment = (results.assessment || 'Unknown').toUpperCase();

    let report = `===============================================\n`;
    report += `  SUPER LUNG CHANGE TRACKER — ANALYSIS REPORT\n`;
    report += `===============================================\n\n`;
    report += `Date: ${dateStr}\n`;
    report += `Assessment: ${assessment}\n`;
    report += `AI Confidence: ${results.confidence || 'N/A'}%\n\n`;

    report += `--- Before Prediction ---\n`;
    if (results.before_prediction) {
        report += `Class: ${results.before_prediction.predicted_class}\n`;
        report += `Confidence: ${results.before_prediction.confidence}%\n`;
        if (results.before_prediction.probabilities) {
            Object.entries(results.before_prediction.probabilities).forEach(([cls, prob]) => {
                report += `  ${cls}: ${prob}%\n`;
            });
        }
    }

    report += `\n--- After Prediction ---\n`;
    if (results.after_prediction) {
        report += `Class: ${results.after_prediction.predicted_class}\n`;
        report += `Confidence: ${results.after_prediction.confidence}%\n`;
        if (results.after_prediction.probabilities) {
            Object.entries(results.after_prediction.probabilities).forEach(([cls, prob]) => {
                report += `  ${cls}: ${prob}%\n`;
            });
        }
    }

    report += `\n--- Summary ---\n${results.summary || 'N/A'}\n`;

    report += `\n--- Key Findings ---\n`;
    (results.findings || []).forEach((f, i) => {
        const icon = f.status === 'improving' ? '↑' : f.status === 'worsening' ? '↓' : '→';
        report += `${icon} ${f.text}\n`;
    });

    report += `\n--- Recommendations ---\n${results.recommendations || 'N/A'}\n`;
    report += `\n===============================================\n`;
    report += `  Generated by Super Lung Change Tracker AI\n`;
    report += `  For research purposes only.\n`;
    report += `===============================================\n`;

    const blob = new Blob([report], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `lung_analysis_report_${now.toISOString().split('T')[0]}.txt`;
    a.click();
    URL.revokeObjectURL(url);
}

// ==========================================
// Theme Toggle (Dark / Light Mode)
// ==========================================
function initTheme() {
    const checkbox = document.getElementById('themeCheckbox');
    if (!checkbox) return;

    // Determine initial theme
    const saved = localStorage.getItem('theme');
    let isDark = false;

    if (saved) {
        isDark = saved === 'dark';
    } else {
        isDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    }

    applyTheme(isDark);
    checkbox.checked = isDark;

    // Listen for toggle
    checkbox.addEventListener('change', () => {
        const dark = checkbox.checked;
        applyTheme(dark);
        localStorage.setItem('theme', dark ? 'dark' : 'light');
    });

    // Listen for OS-level changes
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
        if (!localStorage.getItem('theme')) {
            applyTheme(e.matches);
            checkbox.checked = e.matches;
        }
    });
}

function applyTheme(isDark) {
    const html = document.documentElement;
    if (isDark) {
        html.setAttribute('data-theme', 'dark');
    } else {
        html.removeAttribute('data-theme');
    }
}

// ==========================================
// Utility Functions
// ==========================================
function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function capitalizeFirst(str) {
    if (!str) return '';
    return str.charAt(0).toUpperCase() + str.slice(1);
}

// ==========================================
// Initialize Application
// ==========================================
document.addEventListener('DOMContentLoaded', init);
