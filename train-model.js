// Ambulance Detection Model Training System (MobileNet + Custom Head)

// Global State
const state = {
    ambulanceImages: [],
    otherImages: [],
    model: null,        // custom head (Dense network)
    baseModel: null,    // MobileNetV2 feature extractor
    isTraining: false,
    trainingAccuracy: 0,
    currentEpoch: 0,
    totalEpochs: 20
};

// DOM Elements
const ambulanceUpload = document.getElementById('ambulanceUpload');
const otherUpload = document.getElementById('otherUpload');
const ambulanceInput = document.getElementById('ambulanceInput');
const otherInput = document.getElementById('otherInput');
const ambulanceGrid = document.getElementById('ambulanceGrid');
const otherGrid = document.getElementById('otherGrid');
const ambulanceCount = document.getElementById('ambulanceCount');
const otherCount = document.getElementById('otherCount');
const trainBtn = document.getElementById('trainBtn');
const saveModelBtn = document.getElementById('saveModelBtn');
const loadModelBtn = document.getElementById('loadModelBtn');
const modelFileInput = document.getElementById('modelFileInput');
const testImageBtn = document.getElementById('testImageBtn');
const testImageInput = document.getElementById('testImageInput');
const testResult = document.getElementById('testResult');
const trainingLog = document.getElementById('trainingLog');
const progressFill = document.getElementById('progressFill');
const totalImages = document.getElementById('totalImages');
const currentEpochEl = document.getElementById('currentEpoch');
const trainingAccuracyEl = document.getElementById('trainingAccuracy');
const clearAmbulance = document.getElementById('clearAmbulance');
const clearOther = document.getElementById('clearOther');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    initializeEventListeners();
    loadBaseModel();
});

// Event Listeners
function initializeEventListeners() {
    // Ambulance upload
    ambulanceUpload.addEventListener('click', () => ambulanceInput.click());
    ambulanceInput.addEventListener('change', (e) => handleImageUpload(e, 'ambulance'));

    ambulanceUpload.addEventListener('dragover', (e) => {
        e.preventDefault();
        ambulanceUpload.classList.add('dragover');
    });
    ambulanceUpload.addEventListener('dragleave', () => {
        ambulanceUpload.classList.remove('dragover');
    });
    ambulanceUpload.addEventListener('drop', (e) => {
        e.preventDefault();
        ambulanceUpload.classList.remove('dragover');
        handleImageUpload({ target: { files: e.dataTransfer.files } }, 'ambulance');
    });

    // Other upload
    otherUpload.addEventListener('click', () => otherInput.click());
    otherInput.addEventListener('change', (e) => handleImageUpload(e, 'other'));

    otherUpload.addEventListener('dragover', (e) => {
        e.preventDefault();
        otherUpload.classList.add('dragover');
    });
    otherUpload.addEventListener('dragleave', () => {
        otherUpload.classList.remove('dragover');
    });
    otherUpload.addEventListener('drop', (e) => {
        e.preventDefault();
        otherUpload.classList.remove('dragover');
        handleImageUpload({ target: { files: e.dataTransfer.files } }, 'other');
    });

    // Buttons
    trainBtn.addEventListener('click', startTraining);
    saveModelBtn.addEventListener('click', saveModel);
    loadModelBtn.addEventListener('click', () => modelFileInput.click());
    modelFileInput.addEventListener('change', loadModel);
    testImageBtn.addEventListener('click', () => testImageInput.click());
    testImageInput.addEventListener('change', testImage);
    clearAmbulance.addEventListener('click', () => clearImages('ambulance'));
    clearOther.addEventListener('click', () => clearImages('other'));

    // Initially disable actions
    saveModelBtn.disabled = true;
    testImageBtn.disabled = true;
}

// Load MobileNet base model
async function loadBaseModel() {
    try {
        addLog('Loading MobileNetV2 base model...');
        state.baseModel = await mobilenet.load({ version: 2, alpha: 1.0 });
        addLog('✓ Base model loaded successfully!');
    } catch (error) {
        addLog('✗ Error loading base model: ' + error.message);
        console.error(error);
    }
}

// Handle image upload
function handleImageUpload(event, type) {
    const files = Array.from(event.target.files);

    files.forEach(file => {
        if (!file.type.startsWith('image/')) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            const img = new Image();
            img.src = e.target.result;
            img.onload = () => {
                if (type === 'ambulance') {
                    state.ambulanceImages.push(img);
                    displayImage(img, ambulanceGrid, 'ambulance', state.ambulanceImages.length - 1);
                    ambulanceCount.textContent = state.ambulanceImages.length;
                } else {
                    state.otherImages.push(img);
                    displayImage(img, otherGrid, 'other', state.otherImages.length - 1);
                    otherCount.textContent = state.otherImages.length;
                }
                updateTotalImages();
                checkTrainingReady();
            };
        };
        reader.readAsDataURL(file);
    });

    addLog(`Added ${files.length} ${type} image(s)`);
}

// Display image in grid
function displayImage(img, grid, type, index) {
    const container = document.createElement('div');
    container.className = 'image-item';

    const imgElement = document.createElement('img');
    imgElement.src = img.src;

    const removeBtn = document.createElement('button');
    removeBtn.className = 'remove-btn';
    removeBtn.innerHTML = '<i class="fas fa-times"></i>';
    removeBtn.onclick = () => removeImage(type, index);

    container.appendChild(imgElement);
    container.appendChild(removeBtn);
    grid.appendChild(container);
}

// Remove image
function removeImage(type, index) {
    if (type === 'ambulance') {
        state.ambulanceImages.splice(index, 1);
        ambulanceGrid.innerHTML = '';
        state.ambulanceImages.forEach((img, i) =>
            displayImage(img, ambulanceGrid, 'ambulance', i)
        );
        ambulanceCount.textContent = state.ambulanceImages.length;
    } else {
        state.otherImages.splice(index, 1);
        otherGrid.innerHTML = '';
        state.otherImages.forEach((img, i) =>
            displayImage(img, otherGrid, 'other', i)
        );
        otherCount.textContent = state.otherImages.length;
    }
    updateTotalImages();
    checkTrainingReady();
}

// Clear all images
function clearImages(type) {
    if (confirm(`Clear all ${type} images?`)) {
        if (type === 'ambulance') {
            state.ambulanceImages = [];
            ambulanceGrid.innerHTML = '';
            ambulanceCount.textContent = '0';
        } else {
            state.otherImages = [];
            otherGrid.innerHTML = '';
            otherCount.textContent = '0';
        }
        updateTotalImages();
        checkTrainingReady();
        addLog(`Cleared all ${type} images`);
    }
}

// Update total images count
function updateTotalImages() {
    const total = state.ambulanceImages.length + state.otherImages.length;
    totalImages.textContent = total;
}

// Check if ready to train
function checkTrainingReady() {
    const ready = state.ambulanceImages.length >= 5 && state.otherImages.length >= 5;
    trainBtn.disabled = !ready || state.isTraining;

    if (!ready && state.ambulanceImages.length > 0 && state.otherImages.length > 0) {
        addLog('⚠ Need at least 5 images per class for training');
    }
}

// Preprocess image for training (same as camera)
function preprocessImage(img) {
    return tf.tidy(() => {
        let tensor = tf.browser.fromPixels(img);
        tensor = tf.image.resizeBilinear(tensor, [224, 224]);
        tensor = tensor.div(127.5).sub(1);
        return tensor.expandDims(0); // [1,224,224,3]
    });
}

// Create custom head model (input: 1280-dim vector)
function createModel() {
    const model = tf.sequential();

    model.add(tf.layers.dense({
        inputShape: [1280],
        units: 128,
        activation: 'relu',
        kernelInitializer: 'heNormal'
    }));

    model.add(tf.layers.dropout({ rate: 0.5 }));

    model.add(tf.layers.dense({
        units: 2,
        activation: 'softmax'
    }));

    model.compile({
        optimizer: tf.train.adam(0.0001),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });

    return model;
}

// Prepare training data (MobileNet embeddings)
async function prepareTrainingData() {
    addLog('Preparing training data...');

    const features = [];
    const labels = [];

    // Ambulance images
    for (const img of state.ambulanceImages) {
        const processed = preprocessImage(img);                        // [1,224,224,3]
        const embedding = state.baseModel.infer(processed, true);      // [1,1280]
        const feature = embedding.squeeze();                           // [1280]
        features.push(feature);
        labels.push([1, 0]); // [ambulance, other]
        processed.dispose();
        embedding.dispose();
    }

    // Other images
    for (const img of state.otherImages) {
        const processed = preprocessImage(img);
        const embedding = state.baseModel.infer(processed, true);
        const feature = embedding.squeeze();                           // [1280]
        features.push(feature);
        labels.push([0, 1]);
        processed.dispose();
        embedding.dispose();
    }

    const xs = tf.stack(features);          // [N,1280]
    const ys = tf.tensor2d(labels);        // [N,2]

    features.forEach(f => f.dispose());

    addLog(`✓ Prepared ${xs.shape[0]} training samples`);
    return { xs, ys };
}

// Start training
async function startTraining() {
    if (state.isTraining) return;

    state.isTraining = true;
    trainBtn.disabled = true;
    saveModelBtn.disabled = true;
    testImageBtn.disabled = true;

    addLog('========================================');
    addLog('Starting training process...');

    try {
        const { xs, ys } = await prepareTrainingData();

        addLog('Creating model architecture (custom head)...');
        state.model = createModel();
        addLog('✓ Model created');
        addLog(`Total parameters: ${state.model.countParams()}`);

        const epochs = state.totalEpochs;
        const batchSize = 8;

        addLog(`Training for ${epochs} epochs...`);
        addLog('========================================');

        await state.model.fit(xs, ys, {
            epochs,
            batchSize,
            validationSplit: 0.2,
            shuffle: true,
            callbacks: {
                onEpochEnd: (epoch, logs) => {
                    const acc = logs.acc || logs.accuracy || 0;
                    const valAcc = logs.val_acc || logs.val_accuracy || 0;
                    const accuracy = (acc * 100).toFixed(2);
                    const loss = logs.loss.toFixed(4);

                    state.currentEpoch = epoch + 1;
                    state.trainingAccuracy = parseFloat(accuracy);

                    currentEpochEl.textContent = `${epoch + 1}/${epochs}`;
                    trainingAccuracyEl.textContent = accuracy + '%';

                    const progress = ((epoch + 1) / epochs) * 100;
                    progressFill.style.width = progress + '%';
                    progressFill.textContent = progress.toFixed(0) + '%';

                    addLog(
                        `Epoch ${epoch + 1}/${epochs} - Loss: ${loss}, ` +
                        `Accuracy: ${accuracy}%, Val Accuracy: ${(valAcc * 100).toFixed(2)}%`
                    );
                },
                onTrainEnd: () => {
                    addLog('========================================');
                    addLog('✓ Training completed successfully!');
                    addLog(`Final Accuracy: ${state.trainingAccuracy.toFixed(2)}%`);

                    if (state.trainingAccuracy >= 90) {
                        addLog('🎉 Excellent accuracy achieved!');
                    } else if (state.trainingAccuracy >= 75) {
                        addLog('✓ Good accuracy achieved!');
                    } else {
                        addLog('⚠ Consider adding more training images for better accuracy');
                    }

                    saveModelBtn.disabled = false;
                    testImageBtn.disabled = false;
                }
            }
        });

        xs.dispose();
        ys.dispose();
    } catch (error) {
        addLog('✗ Training error: ' + error.message);
        console.error(error);
    } finally {
        state.isTraining = false;
        trainBtn.disabled = false;
        checkTrainingReady();
    }
}

// Save trained model (head only)
async function saveModel() {
    if (!state.model) {
        alert('No trained model to save!');
        return;
    }

    try {
        addLog('Saving model...');
        await state.model.save('downloads://ambulance-detection-model');

        const metadata = {
            modelType: 'ambulance-detection-head',
            accuracy: state.trainingAccuracy,
            trainingDate: new Date().toISOString(),
            ambulanceImages: state.ambulanceImages.length,
            otherImages: state.otherImages.length,
            epochs: state.totalEpochs,
            baseModel: 'MobileNetV2 (version:2, alpha:1.0)',
            inputShape: [1280]
        };

        const metadataBlob = new Blob([JSON.stringify(metadata, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(metadataBlob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'ambulance-detection-model-metadata.json';
        a.click();

        addLog('✓ Model and metadata saved successfully!');
        alert(
            'Model saved! You will download:\n' +
            '• ambulance-detection-model.json\n' +
            '• weights file(s)\n' +
            '• metadata.json\n\n' +
            'Put the model files into /ambulance-detection-model/ in your project.'
        );
    } catch (error) {
        addLog('✗ Error saving model: ' + error.message);
        console.error(error);
    }
}

// Dummy load (for future extension)
async function loadModel(event) {
    const file = event.target.files[0];
    if (!file) return;

    addLog('Model loading from file is not implemented in this offline trainer.');
    alert('For now, please train & save a model, then copy the downloaded files into /ambulance-detection-model/ for the camera page.');
}

// Test image with trained model
async function testImage(event) {
    const file = event.target.files[0];
    if (!file || !state.model || !state.baseModel) return;

    const reader = new FileReader();
    reader.onload = async (e) => {
        const img = new Image();
        img.src = e.target.result;

        img.onload = async () => {
            try {
                addLog('Testing image...');

                const processed = preprocessImage(img);                  // [1,224,224,3]
                const embedding = state.baseModel.infer(processed, true);// [1,1280]
                const feature = embedding.squeeze();                     // [1280]
                const input = feature.expandDims(0);                     // [1,1280]

                const prediction = state.model.predict(input);
                const scores = await prediction.data();

                const ambulanceScore = scores[0];
                const otherScore = scores[1];
                const isAmbulance = ambulanceScore > otherScore;
                const confidence = Math.max(ambulanceScore, otherScore) * 100;

                testResult.style.display = 'block';
                document.getElementById('testImagePreview').src = img.src;
                document.getElementById('predictionLabel').textContent =
                    isAmbulance ? '🚑 AMBULANCE' : '🚗 Other Vehicle';

                const badge = document.getElementById('predictionAccuracy');
                badge.textContent = confidence.toFixed(2) + '% Confidence';
                badge.className = 'accuracy-badge';

                if (confidence >= 90) {
                    badge.classList.add('accuracy-high');
                } else if (confidence >= 70) {
                    badge.classList.add('accuracy-medium');
                } else {
                    badge.classList.add('accuracy-low');
                }

                addLog(`Result: ${isAmbulance ? 'Ambulance' : 'Other'} (${confidence.toFixed(2)}% confidence)`);

                processed.dispose();
                embedding.dispose();
                feature.dispose();
                input.dispose();
                prediction.dispose();
            } catch (error) {
                addLog('✗ Test error: ' + error.message);
                console.error(error);
            }
        };
    };
    reader.readAsDataURL(file);
}

// Add log message
function addLog(message) {
    const logItem = document.createElement('div');
    logItem.className = 'log-item';
    const timestamp = new Date().toLocaleTimeString();
    logItem.textContent = `[${timestamp}] ${message}`;
    trainingLog.insertBefore(logItem, trainingLog.firstChild);

    while (trainingLog.children.length > 50) {
        trainingLog.removeChild(trainingLog.lastChild);
    }
}

console.log('%c Ambulance Detection Training System ',
    'background: #667eea; color: white; font-size: 18px; padding: 10px;');
console.log('%c Using MobileNetV2 + Custom Dense Head ',
    'background: #10b981; color: white; font-size: 14px; padding: 5px;');
