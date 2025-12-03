// Smart Road Camera Detection System (Hybrid: MobileNet + Custom Ambulance Model)

// State Management
const state = {
    cameraActive: false,
    modelLoaded: false,
    detectionActive: false,
    vehicleCount: 0,
    ambulanceCount: 0,
    currentStream: null,
    currentCamera: 'user',
    detectionLog: [],
    baseModel: null,      // MobileNetV2
    customHead: null,     // your trained head (loaded from files)
    useCustomModel: false,
    fps: 0,
    lastFrameTime: 0,
    autoSend: true,
    lastAmbulanceDetection: 0
};

// DOM Elements
const videoElement = document.getElementById('videoElement');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const detectionOverlay = document.getElementById('detectionOverlay');
const loadingIndicator = document.getElementById('loadingIndicator');

// Controls
const btnStartCamera = document.getElementById('btnStartCamera');
const btnStopCamera = document.getElementById('btnStopCamera');
const btnSwitchCamera = document.getElementById('btnSwitchCamera');
const btnCapture = document.getElementById('btnCapture');
const btnClearLog = document.getElementById('btnClearLog');
const btnCloseModal = document.getElementById('btnCloseModal');
const autoSendToggle = document.getElementById('autoSendToggle');

// NEW: custom model loader controls
const btnLoadCustomModel = document.getElementById('btnLoadCustomModel');
const modelFilesInput = document.getElementById('modelFilesInput');

// Display Elements
const cameraStatus = document.getElementById('cameraStatus');
const vehicleCountEl = document.getElementById('vehicleCount');
const ambulanceCountEl = document.getElementById('ambulanceCount');
const detectionRateEl = document.getElementById('detectionRate');
const modelStatusEl = document.getElementById('modelStatus');
const fpsCounterEl = document.getElementById('fpsCounter');
const logContent = document.getElementById('logContent');
const alertBox = document.getElementById('alertBox');
const alertMessage = document.getElementById('alertMessage');
const emergencyModal = document.getElementById('emergencyModal');

// Initialize
document.addEventListener('DOMContentLoaded', async () => {
    initializeEventListeners();
    await loadModel(); // load MobileNet only; custom model is loaded via file input
});

// Event Listeners
function initializeEventListeners() {
    // Camera controls
    btnStartCamera.addEventListener('click', startCamera);
    btnStopCamera.addEventListener('click', stopCamera);
    btnSwitchCamera.addEventListener('click', switchCamera);
    btnCapture.addEventListener('click', captureFrame);
    btnClearLog.addEventListener('click', clearLog);
    btnCloseModal.addEventListener('click', closeEmergencyModal);

    autoSendToggle.addEventListener('change', (e) => {
        state.autoSend = e.target.checked;
        addLog('system', `Auto-send ${state.autoSend ? 'enabled' : 'disabled'}`);
    });

    // Custom model loader (works even with file://, no CORS)
    if (btnLoadCustomModel && modelFilesInput) {
        btnLoadCustomModel.addEventListener('click', () => modelFilesInput.click());
        modelFilesInput.addEventListener('change', loadCustomModelFromFiles);
    }

    // Navigation buttons (optional)
    const btnRoute = document.getElementById('btn-route');
    const btnTrainModel = document.getElementById('btn-train-model');
    const btnCamera = document.getElementById('btn-camera');

    if (btnRoute) {
        btnRoute.addEventListener('click', () => {
            window.location.href = 'pathfinding.html';
        });
    }

    if (btnTrainModel) {
        btnTrainModel.addEventListener('click', () => {
            window.location.href = 'train-model.html';
        });
    }

    if (btnCamera) {
        btnCamera.addEventListener('click', () => {
            window.location.href = 'ambulance-detection.html';
        });
    }
}

// Load only MobileNet at startup; custom model via file input
async function loadModel() {
    try {
        showAlert('Loading MobileNet model...', 'info');
        modelStatusEl.textContent = 'Loading MobileNet...';

        addLog('system', 'Loading MobileNetV2 base model...');
        state.baseModel = await mobilenet.load({ version: 2, alpha: 1.0 });
        addLog('system', '✓ MobileNetV2 loaded');

        state.useCustomModel = false;
        state.modelLoaded = true;

        modelStatusEl.textContent = 'MobileNet only ✓';
        showAlert('Base MobileNet loaded. You can load your custom model from files.', 'success');

        console.log(
            '%c Camera model mode: MOBILE-NET ONLY',
            'background:#f59e0b;color:#fff;padding:4px 8px;border-radius:4px;'
        );
    } catch (error) {
        console.error('Error loading MobileNet base model:', error);
        modelStatusEl.textContent = 'Failed ✗';
        showAlert('Failed to load MobileNet model', 'danger');
        addLog('system', '✗ Model loading failed: ' + error.message);
    }
}

// Load custom head from user-selected files (works with file://)
async function loadCustomModelFromFiles(event) {
    const files = Array.from(event.target.files || []);
    if (!files.length) return;

    try {
        showAlert('Loading custom model from files...', 'info');
        addLog('system', `Loading custom model from ${files.length} file(s)...`);

        // tf.io.browserFiles expects [modelJson, weights...]
        const ioHandler = tf.io.browserFiles(files);
        const model = await tf.loadLayersModel(ioHandler);

        // Dispose old head if exists
        if (state.customHead) {
            state.customHead.dispose();
        }
        state.customHead = model;
        state.useCustomModel = true;

        modelStatusEl.textContent = 'Hybrid: Custom + MobileNet ✓';
        showAlert('Custom model loaded – hybrid mode active', 'success');

        console.log(
            '%c Camera model mode: HYBRID (MobileNet + Custom head)',
            'background:#10b981;color:#fff;padding:4px 8px;border-radius:4px;'
        );
        addLog('system', 'Hybrid mode enabled (MobileNet + custom head from files)');
    } catch (error) {
        state.customHead = null;
        state.useCustomModel = false;

        console.error('Error loading custom model from files:', error);
        showAlert('Failed to load custom model. Using MobileNet only.', 'danger');
        modelStatusEl.textContent = 'MobileNet only ✓';

        console.log(
            '%c Camera model mode: MOBILE-NET ONLY (custom load failed)',
            'background:#ef4444;color:#fff;padding:4px 8px;border-radius:4px;'
        );
        addLog('system', 'Custom model load failed, falling back to MobileNet only');
    } finally {
        // Allow re-selecting same files
        modelFilesInput.value = '';
    }
}

// Start Camera
async function startCamera() {
    try {
        if (!state.modelLoaded) {
            showAlert('Please wait for the AI model to load', 'warning');
            return;
        }

        const constraints = {
            video: {
                facingMode: state.currentCamera,
                width: { ideal: 1280 },
                height: { ideal: 720 }
            }
        };

        state.currentStream = await navigator.mediaDevices.getUserMedia(constraints);
        videoElement.srcObject = state.currentStream;

        videoElement.onloadedmetadata = () => {
            canvas.width = videoElement.videoWidth;
            canvas.height = videoElement.videoHeight;

            state.cameraActive = true;
            updateCameraStatus(true);
            updateButtons(true);
            loadingIndicator.style.display = 'none';

            addLog('system', 'Camera started successfully');
            showAlert('Camera active - Detection started', 'success');

            state.detectionActive = true;
            detectObjects();
        };
    } catch (error) {
        console.error('Error accessing camera:', error);
        showAlert('Failed to access camera. Please check permissions.', 'danger');
        addLog('system', 'Camera access denied or unavailable');
    }
}

// Stop Camera
function stopCamera() {
    if (state.currentStream) {
        state.currentStream.getTracks().forEach(track => track.stop());
        videoElement.srcObject = null;
        state.currentStream = null;
    }

    state.cameraActive = false;
    state.detectionActive = false;
    updateCameraStatus(false);
    updateButtons(false);
    clearDetectionOverlay();

    addLog('system', 'Camera stopped');
    showAlert('Camera stopped', 'info');
}

// Switch Camera
async function switchCamera() {
    state.currentCamera = state.currentCamera === 'user' ? 'environment' : 'user';
    stopCamera();
    await new Promise(resolve => setTimeout(resolve, 500));
    startCamera();
}

// Capture Frame
function captureFrame() {
    if (!state.cameraActive) return;

    ctx.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
    const imageData = canvas.toDataURL('image/png');

    const link = document.createElement('a');
    link.download = `capture_${Date.now()}.png`;
    link.href = imageData;
    link.click();

    addLog('system', 'Frame captured successfully');
    showAlert('Frame captured', 'success');
}

// Preprocess image (same as training)
function preprocessImage(imageElement) {
    return tf.tidy(() => {
        let tensor = tf.browser.fromPixels(imageElement);
        tensor = tf.image.resizeBilinear(tensor, [224, 224]);
        tensor = tensor.div(127.5).sub(1);
        return tensor.expandDims(0); // [1,224,224,3]
    });
}

// Main Detection Loop
async function detectObjects() {
    if (!state.detectionActive || !state.modelLoaded) return;

    // FPS
    const currentTime = performance.now();
    if (state.lastFrameTime > 0) {
        state.fps = Math.round(1000 / (currentTime - state.lastFrameTime));
        fpsCounterEl.textContent = state.fps;
    }
    state.lastFrameTime = currentTime;

    try {
        if (state.useCustomModel && state.customHead) {
            await detectWithHybridModel();
        } else {
            await detectWithBaseModel();
        }
    } catch (error) {
        console.error('Detection error:', error);
    }

    setTimeout(() => requestAnimationFrame(detectObjects), 100); // ~10 FPS
}

// Hybrid Detection: MobileNet embeddings + custom head
async function detectWithHybridModel() {
    if (!state.baseModel || !state.customHead) {
        return detectWithBaseModel();
    }

    let pCustomAmb = 0;
    const processed = preprocessImage(videoElement);           // [1,224,224,3]

    try {
        const embedding = state.baseModel.infer(processed, true);  // [1,1280]
        const feature = embedding.squeeze();                       // [1280]
        const input = feature.expandDims(0);                       // [1,1280]

        const customPred = state.customHead.predict(input);        // [1,2]
        const customScores = await customPred.data();
        pCustomAmb = customScores[0];                              // [ambulance, other]

        customPred.dispose();
        input.dispose();
        feature.dispose();
        embedding.dispose();
    } catch (err) {
        console.error('Custom head prediction error:', err);
    } finally {
        processed.dispose();
    }

    // MobileNet ambulance probability from class names
    let pMobileAmb = 0;
    try {
        const preds = await state.baseModel.classify(videoElement);
        preds.forEach(p => {
            const name = p.className.toLowerCase();
            if (
                name.includes('ambulance') ||
                name.includes('emergency vehicle') ||
                (name.includes('emergency') && name.includes('truck'))
            ) {
                pMobileAmb = Math.max(pMobileAmb, p.probability);
            }
        });
    } catch (err) {
        console.error('MobileNet classify error:', err);
    }

    // Fuse probabilities
    const alpha = 0.8; // trust your head 80%, MobileNet 20%
    const pFinalAmb = alpha * pCustomAmb + (1 - alpha) * pMobileAmb;
    const confidence = pFinalAmb * 100;

    clearDetectionOverlay();

    const THRESHOLD = 0.7;
    if (pFinalAmb >= THRESHOLD) {
        handleAmbulanceDetection('ambulance', confidence);
        createFullScreenDetection('AMBULANCE', confidence);
    }

    detectionRateEl.textContent = Math.round(confidence) + '%';
}

// Detect using base MobileNet (no custom head)
async function detectWithBaseModel() {
    if (!state.baseModel) return;

    try {
        const predictions = await state.baseModel.classify(videoElement);

        clearDetectionOverlay();

        let bestAmbProb = 0;

        predictions.forEach(prediction => {
            const className = prediction.className.toLowerCase();
            const probability = prediction.probability;

            const vehicleKeywords = ['ambulance', 'car', 'truck', 'bus', 'vehicle', 'van', 'emergency'];
            const isVehicleRelated = vehicleKeywords.some(keyword => className.includes(keyword));

            if (isVehicleRelated && probability > 0.3) {
                if (className.includes('ambulance') || className.includes('emergency')) {
                    bestAmbProb = Math.max(bestAmbProb, probability);
                }
            }
        });

        const confidence = bestAmbProb * 100;
        if (bestAmbProb > 0.7) {
            handleAmbulanceDetection('ambulance', confidence);
            createFullScreenDetection('AMBULANCE', confidence);
        }

        detectionRateEl.textContent = Math.round(confidence) + '%';
    } catch (error) {
        console.error('Base model detection error:', error);
    }
}

// Create full-screen detection indicator
function createFullScreenDetection(className, confidence) {
    const indicator = document.createElement('div');
    indicator.style.cssText = `
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        background: rgba(239, 68, 68, 0.9);
        color: white;
        padding: 2rem 3rem;
        border-radius: 20px;
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        z-index: 10;
        box-shadow: 0 10px 40px rgba(0,0,0,0.5);
        border: 4px solid white;
    `;
    indicator.innerHTML = `
        <div style="font-size: 3rem; margin-bottom: 1rem;">🚑</div>
        <div>AMBULANCE DETECTED</div>
        <div style="font-size: 1.2rem; margin-top: 0.5rem;">${Math.round(confidence)}% Confidence</div>
    `;

    detectionOverlay.appendChild(indicator);

    setTimeout(() => {
        if (indicator.parentNode) {
            indicator.parentNode.removeChild(indicator);
        }
    }, 2000);
}

// Handle Ambulance Detection
function handleAmbulanceDetection(className, confidence) {
    const now = Date.now();
    if (!state.lastAmbulanceDetection || now - state.lastAmbulanceDetection > 3000) {
        state.ambulanceCount++;
        updateCounter(ambulanceCountEl, state.ambulanceCount);
        state.lastAmbulanceDetection = now;

        addLog('ambulance', `🚨 EMERGENCY: Ambulance detected (${Math.round(confidence)}% confidence)`);
        showAlert('EMERGENCY VEHICLE DETECTED!', 'danger');
        showEmergencyModal();

        if (state.autoSend) {
            sendToMainDashboard('ambulance');
        }

        console.log('🚨 AMBULANCE ALERT!');
    }
}

// Clear Detection Overlay
function clearDetectionOverlay() {
    detectionOverlay.innerHTML = '';
}

// Update Camera Status
function updateCameraStatus(active) {
    if (active) {
        cameraStatus.textContent = 'Camera Active';
        cameraStatus.className = 'camera-status active';
    } else {
        cameraStatus.textContent = 'Camera Inactive';
        cameraStatus.className = 'camera-status inactive';
    }
}

// Update Buttons State
function updateButtons(cameraActive) {
    btnStartCamera.disabled = cameraActive;
    btnStopCamera.disabled = !cameraActive;
    btnSwitchCamera.disabled = !cameraActive;
    btnCapture.disabled = !cameraActive;
}

// Update Counter with Animation
function updateCounter(element, value) {
    element.style.transform = 'scale(1.2)';
    setTimeout(() => {
        element.textContent = value;
        element.style.transform = 'scale(1)';
    }, 150);
}

// Show Alert
function showAlert(message, type = 'info') {
    alertBox.style.display = 'block';
    alertMessage.textContent = message;

    alertBox.className = 'alert-box';
    if (type === 'danger') {
        alertBox.classList.add('danger');
    }

    setTimeout(() => {
        if (type !== 'danger') {
            alertBox.style.display = 'none';
        }
    }, 3000);
}

// Show Emergency Modal
function showEmergencyModal() {
    emergencyModal.classList.add('show');
    setTimeout(() => {
        closeEmergencyModal();
    }, 5000);
}

// Close Emergency Modal
function closeEmergencyModal() {
    emergencyModal.classList.remove('show');
}

// Add Log Entry
function addLog(type, message) {
    const logEntry = {
        type,
        message,
        timestamp: new Date()
    };

    state.detectionLog.unshift(logEntry);

    const logItem = document.createElement('div');
    logItem.className = `log-item ${type}`;

    let icon = 'fa-info-circle';
    if (type === 'vehicle') icon = 'fa-car';
    if (type === 'ambulance') icon = 'fa-ambulance';
    if (type === 'system') icon = 'fa-cog';

    logItem.innerHTML = `
        <div class="log-icon">
            <i class="fas ${icon}"></i>
        </div>
        <div class="log-details">
            <span class="log-text">${message}</span>
            <span class="log-time">${getTimeAgo(logEntry.timestamp)}</span>
        </div>
    `;

    logContent.insertBefore(logItem, logContent.firstChild);

    if (logContent.children.length > 50) {
        logContent.removeChild(logContent.lastChild);
    }
}

// Get Time Ago String
function getTimeAgo(timestamp) {
    const seconds = Math.floor((new Date() - timestamp) / 1000);

    if (seconds < 10) return 'Just now';
    if (seconds < 60) return `${seconds} seconds ago`;

    const minutes = Math.floor(seconds / 60);
    if (minutes < 60) return `${minutes} minute${minutes > 1 ? 's' : ''} ago`;

    const hours = Math.floor(minutes / 60);
    if (hours < 24) return `${hours} hour${hours > 1 ? 's' : ''} ago`;

    const days = Math.floor(hours / 24);
    return `${days} day${days > 1 ? 's' : ''} ago`;
}

// Clear Log
function clearLog() {
    if (confirm('Are you sure you want to clear the detection log?')) {
        state.detectionLog = [];
        logContent.innerHTML = `
            <div class="log-item system">
                <div class="log-icon">
                    <i class="fas fa-trash"></i>
                </div>
                <div class="log-details">
                    <span class="log-text">Detection log cleared</span>
                    <span class="log-time">Just now</span>
                </div>
            </div>
        `;
    }
}

// Send Detection to Main Dashboard
function sendToMainDashboard(type) {
    if (window.opener && window.opener.SmartRoad) {
        if (type === 'ambulance') {
            window.opener.SmartRoad.triggerAmbulance();
            console.log('Sent ambulance detection to main dashboard');
        }
    } else {
        const detection = {
            type,
            timestamp: new Date().toISOString(),
            count: type === 'ambulance' ? state.ambulanceCount : state.vehicleCount
        };

        localStorage.setItem('lastDetection', JSON.stringify(detection));
        console.log('Stored detection in localStorage');
    }
}

// Update log timestamps periodically
setInterval(() => {
    const timeElements = logContent.querySelectorAll('.log-time');
    timeElements.forEach((el, index) => {
        if (state.detectionLog[index]) {
            el.textContent = getTimeAgo(state.detectionLog[index].timestamp);
        }
    });
}, 60000);

// Cleanup on page unload
window.addEventListener('beforeunload', () => {
    if (state.currentStream) {
        state.currentStream.getTracks().forEach(track => track.stop());
    }
    if (state.customHead) {
        state.customHead.dispose();
    }
    if (state.baseModel) {
        state.baseModel.dispose();
    }
});

// Console welcome message
console.log('%c Smart Road Camera Detection ',
    'background: #667eea; color: white; font-size: 20px; padding: 10px;');
console.log('%c Hybrid-ready (MobileNet + optional Custom Head) ',
    'background: #10b981; color: white; font-size: 14px; padding: 5px;');
console.log('Camera detection system initialized.');

// Export functions
window.CameraDetection = {
    startCamera,
    stopCamera,
    getState: () => ({ ...state })
};
