// ============================================
// GLOBAL STATE & REFERENCES
// ============================================

const canvas = document.getElementById('battlefield');
const ctx = canvas.getContext('2d');
const consoleDiv = document.getElementById('console');
const totalCountEl = document.getElementById('totalCount');
const clearBtn = document.getElementById('clearBtn');
const trainBtn = document.getElementById('trainBtn');
const countryBtns = document.querySelectorAll('.country-btn');
const modeBtns = document.querySelectorAll('.mode-btn');
const currentFlagEl = document.getElementById('currentFlag');
const currentCountryEl = document.getElementById('currentCountry');
const wasmStatusEl = document.getElementById('wasmStatus');
const instructionTextEl = document.getElementById('instructionText');
const modeExplanationEl = document.getElementById('modeExplanation');
const epochsSlider = document.getElementById('epochsSlider');
const epochsValue = document.getElementById('epochsValue');
const learningRateSlider = document.getElementById('learningRateSlider');
const learningRateValue = document.getElementById('learningRateValue');
const useStepFunctionCheck = document.getElementById('useStepFunction');
const showBoundaryCheck = document.getElementById('showBoundary');
const colorRegionsCheck = document.getElementById('colorRegions');
const trainingStats = document.getElementById('trainingStats');
const accuracyValue = document.getElementById('accuracyValue');
const statusValue = document.getElementById('statusValue');

// Optimizer
const optimizerSelect = document.getElementById('optimizerSelect');
const trainingTimeValue = document.getElementById('trainingTimeValue');
const optimizerUsedValue = document.getElementById('optimizerUsedValue');

// Loss curve
const lossCurvePanel = document.getElementById('lossCurvePanel');
const lossChart = document.getElementById('lossChart');
let lossChartInstance = null;


// Phase 3 (Multi-Layer Multi-Neuron)
let networkArchitecture = [2, 8, 8, 6]; // Default: 2 inputs, 2 hidden (8 neurons each), output
let numHiddenLayers = 2;
const networkConfigPanel = document.getElementById('networkConfigPanel');
const numLayersSlider = document.getElementById('numLayersSlider');
const numLayersValue = document.getElementById('numLayersValue');
const layersConfigDiv = document.getElementById('layersConfig');
const architectureSummary = document.getElementById('architectureSummary');
const paramCountEl = document.getElementById('paramCount');
const hiddenActivationSelect = document.getElementById('hiddenActivation');
const taskTypeSelect = document.getElementById('taskType');

// State
let wasmReady = false;
let neuronTrained = false;
let decisionBoundary = null;
let currentCountry = 'usa';
let currentMode = 0; // 0=SingleNeuron, 1=SingleLayer, 2=DeepNetwork
let soldiers = [];
let selectedCountries = new Set();
let worldMapImg = null;
let activeCountriesArray = [];
let currentTask = 0; // 0 = Classification, 1 = Regression

// Country configurations
const countries = {
    usa: { name: 'USA', flag: '🇺🇸', color: '#ff4757', secondaryColor: '#ff6b81' },
    russia: { name: 'Russia', flag: '🇷🇺', color: '#5f97ff', secondaryColor: '#3742fa' },
    china: { name: 'China', flag: '🇨🇳', color: '#ffdd59', secondaryColor: '#feca57' },
    uk: { name: 'UK', flag: '🇬🇧', color: '#a29bfe', secondaryColor: '#6c5ce7' },
    france: { name: 'France', flag: '🇫🇷', color: '#0984e3', secondaryColor: '#74b9ff' },
    germany: { name: 'Germany', flag: '🇩🇪', color: '#fdcb6e', secondaryColor: '#f9ca24' }
};

// Mode explanations
const modeExplanations = {
    0: { // Single Neuron
        title: "🔵 Single Neuron (Perceptron)",
        description: `
            <h4>What is a Perceptron?</h4>
            <pre>
Input Layer    Neuron    Output
   x ─────┐
          ├──> ⚪ ──> 0 or 1
   y ─────┘
            </pre>
            <p>The simplest neural network - just ONE neuron! It learns to draw a straight line that separates two classes.</p>
            
            <ul>
                <li>✅ Can separate 2 countries with a straight line</li>
                <li>❌ Cannot handle curved boundaries</li>
                <li>❌ Cannot classify more than 2 classes</li>
            </ul>
            
            <p style="color: #ffc107; margin-top: 10px;"><strong>⚠️ Important:</strong> You can only select 2 countries. After placing soldiers from 2 countries, other countries will be automatically disabled.</p>
        `
    },
    1: { // Single Layer (Phase 2)
        title: "🔵🔵🔵 Single Layer Multi-Neuron",
        description: `
            <h4>Multiple Neurons in Parallel</h4>
            <pre>
Input      Neurons       Output
        ┌─ ⚪ ─┐
  x ───┼─ ⚪ ──┼──> probabilities
  y ───┼─ ⚪ ──┘    for each class
        └─ ⚪ ─┘
            </pre>
            <p>Multiple neurons working together - one neuron per class!</p>
            
            <ul>
                <li>✅ Can classify all 6 countries</li>
                <li>✅ Each neuron specializes in one class</li>
                <li>❌ Still only straight line boundaries</li>
            </ul>
            
            <p style="color: #4caf50; margin-top: 10px;"><strong>✅ Freedom:</strong> You can select as many countries as you want (2-6)!</p>
            
            <p style="color: #667eea;"><em>Available in Phase 2</em></p>
        `
    },
    2: { // Deep Network (Phase 3)
        title: "🧠 Multi-Layer Network (Deep Learning)",
        description: `
            <h4>Hidden Layers for Complex Patterns</h4>
            <pre>
Input   Hidden    Hidden    Output
       ┌─ ⚪ ─┐
  x ───┼─ ⚪ ──┼─ ⚪ ─┐
       │       │      ├──> classes
  y ───┼─ ⚪ ──┼─ ⚪ ─┘
       └─ ⚪ ─┘
            </pre>
            <p>Multiple layers of neurons! Hidden layers learn complex transformations.</p>
            
            <ul>
                <li>✅ Learn curved, circular boundaries</li>
                <li>✅ Handle complex patterns</li>
                <li>✅ Classify all 6 countries</li>
                <li>✅ True deep learning power!</li>
            </ul>
            
            <p style="color: #667eea;"><em>Available in Phase 3</em></p>
        `
    }
};

// ============================================
// UTILITY FUNCTIONS
// ============================================

function logToConsole(message, type = 'new') {
    const line = document.createElement('div');
    line.className = `console-line ${type}`;
    const timestamp = new Date().toLocaleTimeString();
    line.textContent = `[${timestamp}] ${message}`;
    consoleDiv.appendChild(line);
    consoleDiv.scrollTop = consoleDiv.scrollHeight;
}

function resizeCanvas() {
    const container = canvas.parentElement;
    canvas.width = container.clientWidth;
    canvas.height = container.clientHeight;
    
    if (wasmReady) {
        goSetCanvasDimensions(canvas.width, canvas.height);
    }
    
    loadWorldMap();
}

function loadWorldMap() {
    if (!worldMapImg) {
        worldMapImg = new Image();
        worldMapImg.crossOrigin = "anonymous";
        worldMapImg.onload = function() {
            redrawCanvas();
        };
        worldMapImg.src = 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/83/Equirectangular_projection_SW.jpg/2560px-Equirectangular_projection_SW.jpg';
    } else {
        redrawCanvas();
    }
}

// Function Related to Phase 3 (Multi-Layer Multi-Neuron)
// Generate UI for configuring each layer
function generateLayerConfigs() {
    layersConfigDiv.innerHTML = '';
    
    // Input layer (fixed)
    const inputDiv = document.createElement('div');
    inputDiv.className = 'layer-config-item';
    inputDiv.innerHTML = `
        <label><span>Input Layer:</span> 2 neurons (x, y coordinates) - Fixed</label>
    `;
    layersConfigDiv.appendChild(inputDiv);
    
    // Hidden layers (configurable)
    for (let i = 0; i < numHiddenLayers; i++) {
        const layerDiv = document.createElement('div');
        layerDiv.className = 'layer-config-item';
        
        const defaultNeurons = i < networkArchitecture.length - 2 ? 
            networkArchitecture[i + 1] : 8;
        
        layerDiv.innerHTML = `
            <label>
                <span>Hidden Layer ${i + 1}:</span> 
                <span id="layer${i}Value">${defaultNeurons}</span> neurons
            </label>
            <input type="range" id="layer${i}Slider" 
                   min="2" max="16" value="${defaultNeurons}" step="1"
                   class="layer-slider" data-layer="${i}">
        `;
        layersConfigDiv.appendChild(layerDiv);
    }
    
    // Output layer (dynamic based on countries)
    const outputDiv = document.createElement('div');
    outputDiv.className = 'layer-config-item';
    outputDiv.innerHTML = `
        <label><span>Output Layer:</span> <span id="outputLayerSize">N</span> neurons (auto, based on countries)</label>
    `;
    layersConfigDiv.appendChild(outputDiv);
    
    // Add event listeners to sliders
    document.querySelectorAll('.layer-slider').forEach(slider => {
        slider.addEventListener('input', (e) => {
            const layerIndex = parseInt(e.target.dataset.layer);
            const neurons = parseInt(e.target.value);
            document.getElementById(`layer${layerIndex}Value`).textContent = neurons;
            updateArchitecture();
        });
    });
    
    updateArchitecture();
}

// Update network architecture based on current configuration
function updateArchitecture() {
    // Build architecture array
    networkArchitecture = [2]; // Input layer (x, y)
    
    // Add hidden layers
    for (let i = 0; i < numHiddenLayers; i++) {
        const slider = document.getElementById(`layer${i}Slider`);
        if (slider) {
            networkArchitecture.push(parseInt(slider.value));
        } else {
            networkArchitecture.push(8); // Default
        }
    }
    
    // Output layer (will be set based on number of countries)
    const numCountries = Math.max(selectedCountries.size, 2);
    networkArchitecture.push(numCountries);
    
    // Update summary display
    const layers = networkArchitecture.map((n, i) => {
        if (i === 0) return `Input (${n})`;
        if (i === networkArchitecture.length - 1) return `Output (${n})`;
        return `Hidden${i} (${n})`;
    });
    
    architectureSummary.textContent = layers.join(' → ');
    
    // Calculate and display total parameters
    let totalParams = 0;
    for (let i = 0; i < networkArchitecture.length - 1; i++) {
        const weights = networkArchitecture[i] * networkArchitecture[i + 1];
        const biases = networkArchitecture[i + 1];
        totalParams += weights + biases;
    }
    paramCountEl.textContent = totalParams.toLocaleString();
    
    // Update output layer size display
    const outputEl = document.getElementById('outputLayerSize');
    if (outputEl) {
        outputEl.textContent = numCountries;
    }
}

// ============================================
// MODE MANAGEMENT
// ============================================

function updateModeExplanation(mode) {
    const explanation = modeExplanations[mode];
    modeExplanationEl.innerHTML = explanation.description;
    modeExplanationEl.classList.add('active');
}

function onModeChange(newMode) {
    currentMode = newMode;
    
    // Update UI
    modeBtns.forEach(btn => {
        if (parseInt(btn.dataset.mode) === newMode) {
            btn.classList.add('active');
        } else {
            btn.classList.remove('active');
        }
    });
    
    // Update explanation
    updateModeExplanation(newMode);
    
    // Clear everything
    clearEverything();
    
    // Show/hide panels based on mode
    if (newMode === 2) {
        // Deep Network mode
        networkConfigPanel.style.display = 'block';
        generateLayerConfigs(); // Generate UI for layers
    } else {
        networkConfigPanel.style.display = 'none';
    }

    // Update Go backend
    if (wasmReady) {
        goSetMode(newMode);
        if (newMode === 0) {
            // Single Neuron mode
            goInitNeuron(useStepFunctionCheck.checked);
            logToConsole('🔧 Mode: Single Neuron (Binary Classification)', 'info');
            instructionTextEl.textContent = 'Select 2 countries, place soldiers, then train!';
        } else if (newMode === 1) {
            // Single Layer mode (Phase 2)
            logToConsole('🔧 Mode: Single Layer Multi-Neuron (Multi-Class)', 'info');
            instructionTextEl.textContent = 'Select 2-6 countries, place soldiers, then train!';
            // Layer will be initialized when training starts
        } else if (newMode === 2) {
            // Deep Network
            logToConsole('🔧 Mode: Deep Network (Multi-Layer)', 'info');
            instructionTextEl.textContent = 'Configure network, select countries, place soldiers, then train!';
        }
        
    }
}

// ============================================
// SOLDIER MANAGEMENT
// ============================================

function drawSoldier(x, y, country) {
    const config = countries[country];
    
    ctx.shadowColor = config.color;
    ctx.shadowBlur = 15;
    
    // Flag pole
    ctx.strokeStyle = '#8B4513';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, y - 25);
    ctx.stroke();
    
    // Flag
    ctx.shadowBlur = 10;
    ctx.fillStyle = config.color;
    ctx.beginPath();
    ctx.moveTo(x, y - 25);
    ctx.lineTo(x + 20, y - 18);
    ctx.lineTo(x, y - 11);
    ctx.closePath();
    ctx.fill();
    
    ctx.shadowBlur = 0;
    ctx.strokeStyle = config.secondaryColor;
    ctx.lineWidth = 2;
    ctx.stroke();
    
    // Soldier base
    ctx.shadowColor = config.color;
    ctx.shadowBlur = 12;
    ctx.fillStyle = config.color;
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fill();
    
    ctx.shadowBlur = 0;
    ctx.strokeStyle = config.secondaryColor;
    ctx.lineWidth = 2.5;
    ctx.stroke();
    
    // Highlight
    ctx.fillStyle = 'rgba(255, 255, 255, 0.5)';
    ctx.beginPath();
    ctx.arc(x - 2, y - 2, 3, 0, Math.PI * 2);
    ctx.fill();
    
    // Emoji flag
    ctx.shadowBlur = 0;
    ctx.font = 'bold 28px Arial';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(config.flag, x, y - 38);
}

function updateCounts() {
    totalCountEl.textContent = soldiers.length;
    
    // Update train button state based on mode
    if (wasmReady) {
        if (currentMode === 0) {
            // Single Neuron: need exactly 2 countries
            trainBtn.disabled = selectedCountries.size !== 2;
        } else if (currentMode === 1) {
            // Single Layer: need at least 2 countries
            trainBtn.disabled = selectedCountries.size < 2;
        }
    } else {
        trainBtn.disabled = true;
    }
}

function checkCountryLimit() {
    if (currentMode === 0) {
        // Single Neuron mode: max 2 countries
        if (selectedCountries.size >= 2) {
            countryBtns.forEach(btn => {
                if (!selectedCountries.has(btn.dataset.country)) {
                    btn.disabled = true;
                    btn.style.opacity = '0.3';
                }
            });
            
            if (selectedCountries.size === 2) {
                logToConsole('🔒 Two countries selected. Others disabled (Single Neuron mode)', 'warning');
            }
        }
    } else if (currentMode === 1) {
        // Single Layer mode: 2-6 countries allowed
        if (selectedCountries.size >= 2) {
            // Enable training once we have at least 2 countries
            trainBtn.disabled = false;
        }
        
        if (selectedCountries.size >= 6) {
            // All 6 countries selected
            logToConsole('✅ All 6 countries selected!', 'info');
        }
    } else if (currentMode == 2){
        updateArchitecture();
        if (selectedCountries.size >= 2) {
            // Enable training once we have at least 2 countries
            trainBtn.disabled = false;
        }
    }
}

// ============================================
// DRAWING FUNCTIONS
// ============================================

function drawColoredRegions() {
    if (!decisionBoundary) return;
    
    const b = decisionBoundary;
    
    ctx.save();
    ctx.globalAlpha = 0.3;
    
    // Get the two selected countries
    const countriesArray = Array.from(selectedCountries);
    const country0 = countriesArray[0]; // class 0 (target=1)
    const country1 = countriesArray[1]; // class 1 (target=0)
    
    // Draw first country region (above/left of line)
    ctx.fillStyle = countries[country0].color;
    ctx.beginPath();
    if (b.x1 === b.x2) {
        // Vertical line
        ctx.rect(0, 0, b.x1, canvas.height);
    } else {
        ctx.moveTo(0, 0);
        ctx.lineTo(canvas.width, 0);
        ctx.lineTo(b.x2, b.y2);
        ctx.lineTo(b.x1, b.y1);
        ctx.closePath();
    }
    ctx.fill();
    
    // Draw second country region (below/right of line)
    ctx.fillStyle = countries[country1].color;
    ctx.beginPath();
    if (b.x1 === b.x2) {
        // Vertical line
        ctx.rect(b.x1, 0, canvas.width - b.x1, canvas.height);
    } else {
        ctx.moveTo(canvas.width, canvas.height);
        ctx.lineTo(0, canvas.height);
        ctx.lineTo(b.x1, b.y1);
        ctx.lineTo(b.x2, b.y2);
        ctx.closePath();
    }
    ctx.fill();
    
    ctx.restore();
}

function drawMultiClassRegions() {
    if (!wasmReady || !neuronTrained) return;
    if (currentMode !== 1 && currentMode !== 2) return;
    
    ctx.save();
    const gridSize = 20;
    
    for (let x = 0; x < canvas.width; x += gridSize) {
        for (let y = 0; y < canvas.height; y += gridSize) {
            try {
                let probs;
                
                // Get probabilities based on current mode
                if (currentMode === 1) {
                    probs = goGetLayerProbabilities(x, y);
                } else if (currentMode === 2) {
                    probs = goGetNetworkProbabilities(x, y);
                }
                
                // Find class with highest probability
                let maxProb = probs[0];
                let maxIdx = 0;
                for (let i = 1; i < probs.length; i++) {
                    if (probs[i] > maxProb) {
                        maxProb = probs[i];
                        maxIdx = i;
                    }
                }
                
                const country = activeCountriesArray[maxIdx];
                if (country && countries[country]) {
                    ctx.fillStyle = countries[country].color;
                    ctx.globalAlpha = 0.5 * maxProb;
                    ctx.fillRect(x, y, gridSize, gridSize);
                }
            } catch (err) {
                continue;
            }
        }
    }
    ctx.restore();
}

function drawMultiClassBoundaries() {
    if (!wasmReady || !neuronTrained) return;
    if (currentMode !== 1 && currentMode !== 2) return;
    
    ctx.save();
    
    const gridSize = 5;
    const boundaryPoints = [];
    
    for (let x = 0; x < canvas.width - gridSize; x += gridSize) {
        for (let y = 0; y < canvas.height - gridSize; y += gridSize) {
            try {
                let probs1, probs2, probs3;
                
                // Get probabilities based on mode
                if (currentMode === 1) {
                    probs1 = goGetLayerProbabilities(x, y);
                    probs2 = goGetLayerProbabilities(x + gridSize, y);
                    probs3 = goGetLayerProbabilities(x, y + gridSize);
                } else if (currentMode === 2) {
                    probs1 = goGetNetworkProbabilities(x, y);
                    probs2 = goGetNetworkProbabilities(x + gridSize, y);
                    probs3 = goGetNetworkProbabilities(x, y + gridSize);
                }
                
                // Find predicted classes
                let class1 = 0, class2 = 0, class3 = 0;
                let max1 = probs1[0], max2 = probs2[0], max3 = probs3[0];
                
                for (let i = 1; i < probs1.length; i++) {
                    if (probs1[i] > max1) { max1 = probs1[i]; class1 = i; }
                    if (probs2[i] > max2) { max2 = probs2[i]; class2 = i; }
                    if (probs3[i] > max3) { max3 = probs3[i]; class3 = i; }
                }
                
                // Mark boundary points
                if (class1 !== class2) {
                    boundaryPoints.push({ x: x + gridSize / 2, y: y });
                }
                if (class1 !== class3) {
                    boundaryPoints.push({ x: x, y: y + gridSize / 2 });
                }
                
            } catch (err) {
                continue;
            }
        }
    }
    
    // Draw boundaries
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 3;
    ctx.shadowColor = 'rgba(0, 0, 0, 0.7)';
    ctx.shadowBlur = 5;
    
    for (const point of boundaryPoints) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(point.x - 1, point.y - 1, 2, 2);
    }
    
    ctx.restore();
}

function drawDecisionBoundary() {
    if (!decisionBoundary) return;
    
    const b = decisionBoundary;
    
    // Draw line
    ctx.save();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 4;
    ctx.setLineDash([10, 5]);
    ctx.shadowColor = 'rgba(0, 0, 0, 0.5)';
    ctx.shadowBlur = 10;
    
    ctx.beginPath();
    ctx.moveTo(b.x1, b.y1);
    ctx.lineTo(b.x2, b.y2);
    ctx.stroke();
    
    ctx.restore();
    
    // Draw label
    const midX = (b.x1 + b.x2) / 2;
    const midY = (b.y1 + b.y2) / 2;
    
    ctx.save();
    ctx.fillStyle = 'red';
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.7)';
    ctx.lineWidth = 3;
    ctx.font = 'bold 16px Arial';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    
    const label = 'Decision Boundary';
    ctx.strokeText(label, midX, midY - 10);
    ctx.fillText(label, midX, midY - 10);
    
    ctx.restore();
}


// Chart drawing function
function drawLossChart(accuracyHistory, lossHistory, optimizerName) {
    // Show panel
    lossCurvePanel.style.display = 'block';
    
    const ctx = lossChart.getContext('2d');
    
    // Clear previous chart if exists
    if (lossChartInstance) {
        lossChartInstance = null;
    }
    
    // Clear canvas
    ctx.clearRect(0, 0, lossChart.width, lossChart.height);
    
    // Set canvas size
    lossChart.width = lossChart.offsetWidth;
    lossChart.height = 300;
    
    const width = lossChart.width;
    const height = lossChart.height;
    const padding = 50;
    const graphWidth = width - 2 * padding;
    const graphHeight = height - 2 * padding;
    
    // Find min/max for scaling
    const maxLoss = Math.max(...lossHistory);
    const minLoss = Math.min(...lossHistory);
    const maxAccuracy = Math.max(...accuracyHistory);
    const minAccuracy = Math.min(...accuracyHistory);
    
    // Draw background
    ctx.fillStyle = 'rgba(0, 0, 0, 0.3)';
    ctx.fillRect(0, 0, width, height);
    
    // Draw grid
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
    ctx.lineWidth = 1;
    
    for (let i = 0; i <= 5; i++) {
        const y = padding + (graphHeight / 5) * i;
        ctx.beginPath();
        ctx.moveTo(padding, y);
        ctx.lineTo(width - padding, y);
        ctx.stroke();
    }
    
    // Draw axes
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(padding, padding);
    ctx.lineTo(padding, height - padding);
    ctx.lineTo(width - padding, height - padding);
    ctx.stroke();
    
    // Draw loss curve
    ctx.strokeStyle = '#667eea';
    ctx.lineWidth = 3;
    ctx.beginPath();
    
    lossHistory.forEach((loss, i) => {
        const x = padding + (graphWidth * i) / (lossHistory.length - 1);
        const normalizedLoss = (loss - minLoss) / (maxLoss - minLoss || 1);
        const y = height - padding - normalizedLoss * graphHeight;
        
        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    });
    ctx.stroke();
    
    // Draw accuracy curve
    ctx.strokeStyle = '#4caf50';
    ctx.lineWidth = 3;
    ctx.beginPath();
    
    accuracyHistory.forEach((acc, i) => {
        const x = padding + (graphWidth * i) / (accuracyHistory.length - 1);
        const normalizedAcc = (acc - minAccuracy) / (maxAccuracy - minAccuracy || 1);
        const y = height - padding - normalizedAcc * graphHeight;
        
        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    });
    ctx.stroke();
    
    // Draw labels
    ctx.fillStyle = 'white';
    ctx.font = '12px Arial';
    ctx.textAlign = 'right';
    
    // Y-axis labels (Loss)
    for (let i = 0; i <= 5; i++) {
        const loss = minLoss + (maxLoss - minLoss) * (1 - i / 5);
        const y = padding + (graphHeight / 5) * i;
        ctx.fillText(loss.toFixed(3), padding - 10, y + 5);
    }
    
    // X-axis label
    ctx.textAlign = 'center';
    ctx.fillText('Epochs', width / 2, height - 10);
    
    // Title
    ctx.font = 'bold 16px Arial';
    ctx.fillText(`Training Progress - ${optimizerName}`, width / 2, 25);
    
    // Final values
    ctx.font = '12px Arial';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#667eea';
    ctx.fillText(`Final Loss: ${lossHistory[lossHistory.length - 1].toFixed(4)}`, padding + 10, 50);
    ctx.fillStyle = '#4caf50';
    ctx.fillText(`Final Accuracy: ${accuracyHistory[accuracyHistory.length - 1].toFixed(1)}%`, padding + 10, 70);
}


// Function to draw the regression curve
// Function to draw the regression curve
function drawRegressionCurve() {
    if (!wasmReady || !neuronTrained || currentTask !== 1) {
        console.log('Cannot draw curve:', { wasmReady, neuronTrained, currentTask });
        return;
    }
    if (currentMode !== 2) {
        console.log('Not in deep network mode');
        return;
    }
    
    console.log('Drawing regression curve...');
    
    ctx.save();
    
    // Collect all prediction points first
    const predictions = [];
    for (let x = 0; x < canvas.width; x += 2) {
        try {
            // Use goGetNetworkProbabilities - it returns a single float for regression
            const predictedYNormalized = goGetNetworkProbabilities(x, 0);
            
            if (predictedYNormalized !== null && predictedYNormalized !== undefined) {
                const predictedY = predictedYNormalized * canvas.height;
                predictions.push({ x, y: predictedY });
            }
        } catch (err) {
            console.error('Prediction error at x=' + x, err);
        }
    }
    
    console.log('Generated predictions:', predictions.length);
    
    if (predictions.length < 2) {
        console.error('Not enough predictions generated!');
        logToConsole('⚠️ Could not generate predictions. Check network output.', 'warning');
        ctx.restore();
        return;
    }
    
    // Draw confidence band (wider, semi-transparent)
    ctx.strokeStyle = 'rgba(102, 126, 234, 0.15)';
    ctx.lineWidth = 30;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    
    ctx.moveTo(predictions[0].x, predictions[0].y);
    for (let i = 1; i < predictions.length; i++) {
        ctx.lineTo(predictions[i].x, predictions[i].y);
    }
    ctx.stroke();
    
    // Draw main prediction curve (smooth and prominent)
    ctx.strokeStyle = '#667eea';
    ctx.lineWidth = 4;
    ctx.shadowColor = '#667eea';
    ctx.shadowBlur = 15;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    
    ctx.moveTo(predictions[0].x, predictions[0].y);
    for (let i = 1; i < predictions.length; i++) {
        ctx.lineTo(predictions[i].x, predictions[i].y);
    }
    ctx.stroke();
    ctx.shadowBlur = 0;
    
    console.log('Curve drawn successfully');
    
    // Draw error lines from each training point to the curve
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 2;
    
    soldiers.forEach((soldier, idx) => {
        try {
            const predictedYNormalized = goGetNetworkProbabilities(soldier.x, 0);
            
            if (predictedYNormalized !== null && predictedYNormalized !== undefined) {
                const predictedY = predictedYNormalized * canvas.height;
                const error = Math.abs(soldier.y - predictedY);
                
                console.log(`Point ${idx}: actual=${soldier.y.toFixed(1)}, predicted=${predictedY.toFixed(1)}, error=${error.toFixed(1)}`);
                
                // Color based on error magnitude
                if (error < 20) {
                    ctx.strokeStyle = 'rgba(76, 175, 80, 0.6)'; // Green for small error
                } else if (error < 50) {
                    ctx.strokeStyle = 'rgba(255, 193, 7, 0.6)'; // Yellow for medium error
                } else {
                    ctx.strokeStyle = 'rgba(244, 67, 54, 0.6)'; // Red for large error
                }
                
                ctx.beginPath();
                ctx.moveTo(soldier.x, soldier.y);
                ctx.lineTo(soldier.x, predictedY);
                ctx.stroke();
            }
        } catch (err) {
            console.error('Error drawing error line for point', idx, err);
        }
    });
    
    ctx.setLineDash([]);
    ctx.restore();
    
    logToConsole('✅ Regression curve rendered', 'info');
}

// Function to draw training points in regression mode
function drawRegressionPoint(x, y, isRecent = false) {
    ctx.save();
    
    // Glow effect
    ctx.shadowColor = isRecent ? '#4caf50' : '#667eea';
    ctx.shadowBlur = 15;
    
    // Outer ring
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.stroke();
    
    // Main point
    ctx.fillStyle = isRecent ? '#4caf50' : '#667eea';
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, Math.PI * 2);
    ctx.fill();
    
    // Inner highlight
    ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
    ctx.beginPath();
    ctx.arc(x - 2, y - 2, 3, 0, Math.PI * 2);
    ctx.fill();
    
    ctx.shadowBlur = 0;
    ctx.restore();
}

// Function to draw connecting line between points (shows pattern)
function drawPatternLine() {
    if (soldiers.length < 2) return;
    
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.lineCap = 'round';
    ctx.beginPath();
    
    // Sort points by x coordinate
    const sortedPoints = [...soldiers].sort((a, b) => a.x - b.x);
    
    ctx.moveTo(sortedPoints[0].x, sortedPoints[0].y);
    for (let i = 1; i < sortedPoints.length; i++) {
        ctx.lineTo(sortedPoints[i].x, sortedPoints[i].y);
    }
    ctx.stroke();
    
    ctx.setLineDash([]);
    ctx.restore();
}

function redrawCanvas() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Draw world map background
    if (worldMapImg && worldMapImg.complete) {
        ctx.globalAlpha = currentTask === 1 ? 0.3 : 1.0; // Fade map in regression mode
        ctx.drawImage(worldMapImg, 0, 0, canvas.width, canvas.height);
        ctx.globalAlpha = 1.0;
    }
    
    // REGRESSION MODE
    if (currentTask === 1) {
        // Draw pattern line connecting training points
        if (soldiers.length >= 2 && !neuronTrained) {
            drawPatternLine();
        }
        
        // Draw regression curve (if trained)
        if (neuronTrained) {
            drawRegressionCurve();
        }
        
        // Draw all training points
        soldiers.forEach((soldier, index) => {
            const isRecent = index === soldiers.length - 1;
            drawRegressionPoint(soldier.x, soldier.y, isRecent);
        });
        
        // Draw legend
        if (neuronTrained) {
            ctx.save();
            ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
            ctx.fillRect(10, 10, 200, 90);
            
            ctx.font = 'bold 14px Arial';
            ctx.fillStyle = '#667eea';
            ctx.fillText('━━━ Predicted Curve', 20, 30);
            
            ctx.fillStyle = '#4caf50';
            ctx.fillText('● Training Points', 20, 55);
            
            ctx.fillStyle = '#ffc107';
            ctx.fillText('┊┊┊ Prediction Error', 20, 80);
            
            ctx.restore();
        }
        
    } 
    // CLASSIFICATION MODE
    else {
        // Draw colored regions
        if (neuronTrained && colorRegionsCheck.checked) {
            if (currentMode === 0 && decisionBoundary) {
                drawColoredRegions();
            } else if (currentMode === 1 || currentMode === 2) {
                drawMultiClassRegions();
            }
        }
        
        // Draw decision boundaries
        if (neuronTrained && showBoundaryCheck.checked) {
            if (currentMode === 0 && decisionBoundary) {
                drawDecisionBoundary();
            } else if (currentMode === 1 || currentMode === 2) {
                drawMultiClassBoundaries();
            }
        }
        
        // Draw soldiers with flags
        soldiers.forEach(soldier => {
            drawSoldier(soldier.x, soldier.y, soldier.country);
        });
    }
    
    updateCounts();
}


function clearEverything() {
    soldiers = [];
    selectedCountries.clear();
    neuronTrained = false;
    decisionBoundary = null;
    
    if (wasmReady) {
        goClearSoldiers();
    }
    
    // Re-enable all countries
    countryBtns.forEach(btn => {
        btn.disabled = false;
        btn.style.opacity = '1';
    });
    
    trainingStats.style.display = 'none';
    trainBtn.disabled = true;
    
    redrawCanvas();
}

// ============================================
// EVENT HANDLERS
// ============================================

// Task change handler
taskTypeSelect.addEventListener('change', (e) => {
    currentTask = parseInt(e.target.value);
    
    if (wasmReady) {
        goSetTask(currentTask);
        logToConsole(`🎯 Task changed to: ${currentTask === 0 ? 'Classification' : 'Regression'}`, 'info');
    }
    
    // Clear everything when switching tasks
    clearEverything();
    
    // Update UI based on task
    if (currentTask === 1) {
        // REGRESSION MODE
        instructionTextEl.textContent = '📊 Click to place points in a pattern (curve, wave, etc.) then train!';
        
        // Hide country selection
        document.querySelector('.country-selector').style.display = 'none';
        document.querySelector('.current-army').style.display = 'none';
        
        // Hide visualization options (not applicable to regression)
        colorRegionsCheck.parentElement.style.display = 'none';
        showBoundaryCheck.parentElement.style.display = 'none';
        
        // Update stats labels
        const accuracyLabel = document.querySelector('.training-stats .stat-item:first-child .stat-label');
        if (accuracyLabel) {
            accuracyLabel.textContent = 'MSE:';
        }
        
        // Only allow deep network for regression
        if (currentMode !== 2) {
            logToConsole('ℹ️ Switching to Deep Network mode (required for regression)', 'info');
            onModeChange(2);
        }
        
        // Disable other modes
        modeBtns.forEach(btn => {
            const mode = parseInt(btn.dataset.mode);
            if (mode !== 2) {
                btn.disabled = true;
                btn.style.opacity = '0.3';
            }
        });
        
        logToConsole('📊 Regression Mode Active', 'info');
        logToConsole('💡 Place points to create any pattern - network will learn the function!', 'info');
        logToConsole('💡 Try: sine wave, parabola, zigzag, or any curve', 'info');
        
    } else {
        // CLASSIFICATION MODE
        if (currentMode === 2) {
            instructionTextEl.textContent = 'Select countries, place soldiers, configure network, then train!';
        } else if (currentMode === 1) {
            instructionTextEl.textContent = 'Select 2-6 countries, place soldiers, then train!';
        } else {
            instructionTextEl.textContent = 'Select 2 countries, place soldiers, then train!';
        }
        
        // Show country selection
        document.querySelector('.country-selector').style.display = 'flex';
        document.querySelector('.current-army').style.display = 'flex';
        
        // Show visualization options
        colorRegionsCheck.parentElement.style.display = 'block';
        showBoundaryCheck.parentElement.style.display = 'block';
        
        // Restore accuracy label
        const accuracyLabel = document.querySelector('.training-stats .stat-item:first-child .stat-label');
        if (accuracyLabel) {
            accuracyLabel.textContent = 'Accuracy:';
        }
        
        // Re-enable all modes
        modeBtns.forEach(btn => {
            btn.disabled = false;
            btn.style.opacity = '1';
        });
    }
    
    redrawCanvas();
});


// Mode buttons
modeBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const mode = parseInt(btn.dataset.mode);
        if (!btn.disabled) {
            onModeChange(mode);
        }
    });
});

// Country buttons
countryBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        if (!wasmReady || btn.disabled) return;
        
        countryBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentCountry = btn.dataset.country;
        currentFlagEl.textContent = countries[currentCountry].flag;
        currentCountryEl.textContent = countries[currentCountry].name;
        logToConsole(`🎖️ Switched to ${countries[currentCountry].name} army`);
    });
});

// Canvas click
canvas.addEventListener('click', (e) => {
    if (!wasmReady) {
        logToConsole('⚠️ Please wait for Go backend to load', 'warning');
        return;
    }
    
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    if (currentTask === 1) {
        // REGRESSION MODE: just add point
        soldiers.push({ x, y, country: 'regression_point' });
        
        try {
            // Use 'usa' as dummy country for Go backend
            goAddSoldier(x, y, 'usa');
            
            if (soldiers.length === 1) {
                logToConsole('✅ First point placed! Keep clicking to create a pattern', 'info');
            } else if (soldiers.length === 5) {
                logToConsole('💡 Good! Add more points to define your curve', 'info');
            } else if (soldiers.length >= 10) {
                logToConsole('🎯 Great pattern! Ready to train when you are', 'info');
                trainBtn.disabled = false;
            }
        } catch (err) {
            logToConsole(`❌ Error: ${err.message}`, 'error');
        }
        
    } else {
        // CLASSIFICATION MODE: existing code
        soldiers.push({ x, y, country: currentCountry });
        selectedCountries.add(currentCountry);
        
        try {
            goAddSoldier(x, y, currentCountry);
        } catch (err) {
            logToConsole(`❌ Error: ${err.message}`, 'error');
        }
        
        checkCountryLimit();
    }
    
    redrawCanvas();
});


//Add hover info to show predictions. 

// canvas.addEventListener('mousemove', (e) => {
//     if (!neuronTrained || !wasmReady) return;
    
//     const rect = canvas.getBoundingClientRect();
//     const x = e.clientX - rect.left;
//     const y = e.clientY - rect.top;
    
//     // Throttle - only update every 100ms
//     if (!canvas.lastHoverUpdate || Date.now() - canvas.lastHoverUpdate > 100) {
//         canvas.lastHoverUpdate = Date.now();
        
//         try {
//             if (currentMode === 1) {
//                 // Show probabilities on hover
//                 const probs = goGetLayerProbabilities(x, y);
//                 let maxProb = 0;
//                 let maxIdx = 0;
                
//                 for (let i = 0; i < probs.length; i++) {
//                     if (probs[i] > maxProb) {
//                         maxProb = probs[i];
//                         maxIdx = i;
//                     }
//                 }
                
//                 const country = activeCountriesArray[maxIdx];
//                 canvas.title = `${countries[country].flag} ${countries[country].name}: ${(maxProb * 100).toFixed(1)}%`;
//             }
//         } catch (err) {
//             // Ignore hover errors
//         }
//     }
// });


// Clear button
clearBtn.addEventListener('click', () => {
    if (!wasmReady) return;
    clearEverything();
    logToConsole('🗑️ Battlefield cleared');
});

// Sliders
epochsSlider.addEventListener('input', (e) => {
    epochsValue.textContent = e.target.value;
});

learningRateSlider.addEventListener('input', (e) => {
    learningRateValue.textContent = parseFloat(e.target.value).toFixed(3);
});

// Activation function checkbox
useStepFunctionCheck.addEventListener('change', (e) => {
    if (wasmReady) {
        goSetActivation(e.target.checked);
    }
});

// Visualization checkboxes
showBoundaryCheck.addEventListener('change', () => redrawCanvas());
colorRegionsCheck.addEventListener('change', () => redrawCanvas());

// Phase 3
// Number of hidden layers slider
numLayersSlider.addEventListener('input', (e) => {
    numHiddenLayers = parseInt(e.target.value);
    numLayersValue.textContent = numHiddenLayers;
    generateLayerConfigs();
    logToConsole(`🔧 Network depth changed to ${numHiddenLayers} hidden layers`, 'info');
});

// Hidden activation selection
hiddenActivationSelect.addEventListener('change', (e) => {
    const actName = e.target.options[e.target.selectedIndex].text;
    logToConsole(`🔧 Hidden activation changed to ${actName}`, 'info');
});

// Train button
trainBtn.addEventListener('click', async () => {
    if (!wasmReady) return;
    
    if (currentMode === 0) {
        // ============================================
        // PHASE 1: Single Neuron (Binary)
        // ============================================
        
        if (selectedCountries.size !== 2) {
            logToConsole('⚠️ Need exactly 2 countries for binary classification!', 'warning');
            return;
        }
        
        trainBtn.disabled = true;
        trainBtn.textContent = '⏳ Training...';
        statusValue.textContent = 'Training...';
        trainingStats.style.display = 'grid';
        
        logToConsole('🎓 Starting binary training...', 'info');
        
        try {
            const countriesArray = Array.from(selectedCountries);
            const dataCount = goPrepareTrainingData(countriesArray[0], countriesArray[1]);
            
            if (dataCount === 0) {
                throw new Error('No training data prepared');
            }
            
            const epochs = parseInt(epochsSlider.value);
            const learningRate = parseFloat(learningRateSlider.value);
            const optimizerType = parseInt(optimizerSelect.value);
            
            // Track training time
            const startTime = performance.now();
            const trainingResult = goTrainNeuron(epochs, learningRate, optimizerType);
            const endTime = performance.now();
            const trainingTime = endTime - startTime;
            
            // Extract accuracy and loss arrays
            const accuracyHistory = [];
            const lossHistory = [];

            for (let i = 0; i < trainingResult.accuracy.length; i++) {
                accuracyHistory.push(trainingResult.accuracy[i]);
                lossHistory.push(trainingResult.loss[i]);
            }

            const finalAccuracy = accuracyHistory[accuracyHistory.length - 1];
            
            decisionBoundary = goGetDecisionBoundary(canvas.width, canvas.height);
            
            neuronTrained = true;
            accuracyValue.textContent = finalAccuracy.toFixed(1) + '%';
            trainingTimeValue.textContent = trainingTime.toFixed(0) + 'ms';
            
            // Display optimizer used
            const optimizerNames = ['None (GD)', 'Momentum', 'Adam'];
            optimizerUsedValue.textContent = optimizerNames[optimizerType] || 'Unknown';
            
            statusValue.textContent = finalAccuracy >= 95 ? '✅ Excellent' : '⚠️ Needs improvement';
            statusValue.style.color = finalAccuracy >= 95 ? '#4caf50' : '#ffc107';
            
            // Draw loss curve
            drawLossChart(accuracyHistory, lossHistory, optimizerNames[optimizerType]);
            
            logToConsole(`✅ Training complete! Accuracy: ${finalAccuracy.toFixed(1)}% | Time: ${trainingTime.toFixed(0)}ms | Optimizer: ${optimizerNames[optimizerType]}`, 'new');
            
            redrawCanvas();
            
        } catch (err) {
            logToConsole(`❌ Training error: ${err.message}`, 'error');
            statusValue.textContent = '❌ Failed';
        }
        
        trainBtn.disabled = false;
        trainBtn.textContent = '🎓 Train Neural Network';
        
    } else if (currentMode === 1) {
        // ============================================
        // PHASE 2: Single Layer (Multi-Class)
        // ============================================
        
        if (selectedCountries.size < 2) {
            logToConsole('⚠️ Need at least 2 countries for multi-class!', 'warning');
            return;
        }
        
        trainBtn.disabled = true;
        trainBtn.textContent = '⏳ Training...';
        statusValue.textContent = 'Training...';
        trainingStats.style.display = 'grid';
        
        logToConsole(`🎓 Starting multi-class training (${selectedCountries.size} classes)...`, 'info');
        
        try {
            // Convert Set to Array and store globally
            activeCountriesArray = Array.from(selectedCountries);
            
            // Initialize layer with correct number of classes
            goInitLayer(activeCountriesArray.length);
            
            // Prepare multi-class data
            const dataCount = goPrepareTrainingDataMultiClass(activeCountriesArray);
            
            if (dataCount === 0) {
                throw new Error('No training data prepared');
            }
            
            const epochs = parseInt(epochsSlider.value);
            const learningRate = parseFloat(learningRateSlider.value);
            const optimizerType = parseInt(optimizerSelect.value);
            
            // Track training time
            const startTime = performance.now();
            // Train layer
            const trainingResult = goTrainLayer(epochs, learningRate, optimizerType);
            const endTime = performance.now();
            const trainingTime = endTime - startTime;
            
            // Extract accuracy and loss
            const accuracyHistory = [];
            const lossHistory = [];
            
            for (let i = 0; i < trainingResult.accuracy.length; i++) {
                accuracyHistory.push(trainingResult.accuracy[i]);
                lossHistory.push(trainingResult.loss[i]);
            }

            const finalAccuracy = accuracyHistory[accuracyHistory.length - 1];
            
            neuronTrained = true;
            accuracyValue.textContent = finalAccuracy.toFixed(1) + '%';
            trainingTimeValue.textContent = trainingTime.toFixed(0) + 'ms';
            
            // Display optimizer used
            const optimizerNames = ['None (GD)', 'Momentum', 'Adam'];
            optimizerUsedValue.textContent = optimizerNames[optimizerType] || 'Unknown';
            
            statusValue.textContent = finalAccuracy >= 95 ? '✅ Excellent' : '⚠️ Needs improvement';
            statusValue.style.color = finalAccuracy >= 95 ? '#4caf50' : '#ffc107';
            
             // Draw loss curve
             drawLossChart(accuracyHistory, lossHistory, optimizerNames[optimizerType]);

            logToConsole(`✅ Multi-class training complete! Accuracy: ${finalAccuracy.toFixed(1)}% | Time: ${trainingTime.toFixed(0)}ms | Optimizer: ${optimizerNames[optimizerType]}`, 'new');
            logToConsole(`📊 Trained on: ${activeCountriesArray.join(', ')}`, 'info');
            
            // Redraw with multi-class visualization
            redrawCanvas();
            
        } catch (err) {
            logToConsole(`❌ Training error: ${err.message}`, 'error');
            statusValue.textContent = '❌ Failed';
            console.error(err);
        }
        
        trainBtn.disabled = false;
        trainBtn.textContent = '🎓 Train Neural Network';
    } else if (currentMode === 2) {
        // ============================================
        // PHASE 3: Deep Network
        // ============================================
        if (currentTask === 1) {
            // REGRESSION TASK
            logToConsole(`🎓 Training Regression Network (${numHiddenLayers} hidden layers)...`, 'info');
            
            try {
                activeCountriesArray = []; // Not used in regression
                
                // For regression, output layer has 1 neuron
                networkArchitecture[networkArchitecture.length - 1] = 1;
                
                // Network input is 1 (just x coordinate)
                networkArchitecture[0] = 1;
                
                logToConsole(`📐 Architecture: ${networkArchitecture.join(' → ')}`, 'info');
                
                // Initialize network
                const activation = parseInt(hiddenActivationSelect.value);
                goInitNetwork(networkArchitecture, activation);
                
                // Prepare regression data
                const dataCount = goPrepareTrainingDataNetwork([]);
                
                if (dataCount === 0) {
                    throw new Error('No training data prepared. Place at least 5 points!');
                }
                
                logToConsole(`📊 Training on ${dataCount} points`, 'info');
                
                const epochs = parseInt(epochsSlider.value);
                const learningRate = parseFloat(learningRateSlider.value);
                const optimizerType = parseInt(optimizerSelect.value);
                
                const startTime = performance.now();
                const result = goTrainNetwork(epochs, learningRate, optimizerType);
                const endTime = performance.now();
                const trainingTime = endTime - startTime;
                
                // Extract metrics
                const accuracyHistory = [];
                const lossHistory = [];
                
                for (let i = 0; i < result.accuracy.length; i++) {
                    accuracyHistory.push(-result.accuracy[i]); // Negative MSE, convert back
                    lossHistory.push(result.loss[i]);
                }
                
                const finalMSE = lossHistory[lossHistory.length - 1];
                const finalRMSE = Math.sqrt(finalMSE);
                
                neuronTrained = true;
                
                // Display MSE instead of accuracy
                accuracyValue.textContent = finalMSE.toFixed(6);
                trainingTimeValue.textContent = trainingTime.toFixed(0) + 'ms';
                
                const optimizerNames = ['None (GD)', 'Momentum', 'Adam'];
                optimizerUsedValue.textContent = optimizerNames[optimizerType] || 'Unknown';
                
                statusValue.textContent = `RMSE: ${finalRMSE.toFixed(4)}`;
                statusValue.style.color = finalMSE < 0.01 ? '#4caf50' : (finalMSE < 0.05 ? '#ffc107' : '#f44336');
                
                // Draw loss curve
                drawLossChart(accuracyHistory.map(mse => -mse * 100), lossHistory, optimizerNames[optimizerType]);
                
                logToConsole(`✅ Regression complete! MSE: ${finalMSE.toFixed(6)} | RMSE: ${finalRMSE.toFixed(4)}`, 'new');
                logToConsole(`⏱️ Training time: ${trainingTime.toFixed(0)}ms`, 'info');
                
                redrawCanvas();
                
            } catch (err) {
                logToConsole(`❌ Training error: ${err.message}`, 'error');
                statusValue.textContent = '❌ Failed';
                console.error(err);
            }
            
        } else {
            if (selectedCountries.size < 2) {
                logToConsole('⚠️ Need at least 2 countries!', 'warning');
                return;
            }
            
            trainBtn.disabled = true;
            trainBtn.textContent = '⏳ Training Deep Network...';
            statusValue.textContent = 'Training...';
            trainingStats.style.display = 'grid';
            
            logToConsole(`🎓 Training Deep Network (${numHiddenLayers} hidden layers)...`, 'info');
            
            try {
                // Update architecture with current country count
                activeCountriesArray = Array.from(selectedCountries);
                networkArchitecture[networkArchitecture.length - 1] = activeCountriesArray.length;
                
                logToConsole(`📐 Architecture: ${networkArchitecture.join(' → ')}`, 'info');
                
                // Initialize network
                const activation = parseInt(hiddenActivationSelect.value);
                goInitNetwork(networkArchitecture, activation);
                
                // Prepare multi-class data
                const dataCount = goPrepareTrainingDataMultiClass(activeCountriesArray);
                
                if (dataCount === 0) {
                    throw new Error('No training data prepared');
                }
                
                const epochs = parseInt(epochsSlider.value);
                const learningRate = parseFloat(learningRateSlider.value);
                const optimizerType = parseInt(optimizerSelect.value);
                
                // Track training time
                const startTime = performance.now();
                // Train network
                const trainingResult = goTrainNetwork(epochs, learningRate, optimizerType);
                const endTime = performance.now();
                const trainingTime = endTime - startTime;
                
                // Extract accuracy and loss
                const accuracyHistory = [];
                const lossHistory = [];
                
                for (let i = 0; i < trainingResult.accuracy.length; i++) {
                    accuracyHistory.push(trainingResult.accuracy[i]);
                    lossHistory.push(trainingResult.loss[i]);
                }
    
                const finalAccuracy = accuracyHistory[accuracyHistory.length - 1];
                
                neuronTrained = true;
                accuracyValue.textContent = finalAccuracy.toFixed(1) + '%';
                trainingTimeValue.textContent = trainingTime.toFixed(0) + 'ms';
                
                // Display optimizer used
                const optimizerNames = ['None (GD)', 'Momentum', 'Adam'];
                optimizerUsedValue.textContent = optimizerNames[optimizerType] || 'Unknown';
                
                statusValue.textContent = finalAccuracy >= 95 ? '✅ Excellent' : '⚠️ Needs improvement';
                statusValue.style.color = finalAccuracy >= 95 ? '#4caf50' : '#ffc107';
                
                // Draw loss curve
                drawLossChart(accuracyHistory, lossHistory, optimizerNames[optimizerType]);
    
                logToConsole(`✅ Deep Network trained! Accuracy: ${finalAccuracy.toFixed(1)}% | Time: ${trainingTime.toFixed(0)}ms | Optimizer: ${optimizerNames[optimizerType]}`, 'new');
                logToConsole(`🧠 Network can learn non-linear patterns!`, 'info');
                
                // Redraw with deep network visualization
                redrawCanvas();
                
            } catch (err) {
                logToConsole(`❌ Training error: ${err.message}`, 'error');
                statusValue.textContent = '❌ Failed';
                console.error(err);
            }
            
            trainBtn.disabled = false;
            trainBtn.textContent = '🎓 Train Neural Network';
        }
        
    }
});

// Window resize
window.addEventListener('resize', resizeCanvas);

// ============================================
// WASM INITIALIZATION
// ============================================

async function initWasm() {
    logToConsole('🔄 Initializing WebAssembly...', 'info');
    
    try {
        const go = new Go();
        
        logToConsole('📦 Fetching main.wasm...', 'info');
        
        const result = await WebAssembly.instantiateStreaming(
            fetch('main.wasm'),
            go.importObject
        );
        
        logToConsole('✅ WASM loaded, starting Go runtime...', 'info');
        
        go.run(result.instance);
        
        await new Promise(resolve => setTimeout(resolve, 100));
        
        // Check functions
        if (typeof goInitNeuron === 'function' && typeof goSetMode === 'function') {
            wasmReady = true;
            
            // Initialize
            goSetMode(0); // Single neuron mode
            goInitNeuron(true); // Start with step function
            goSetCanvasDimensions(canvas.width, canvas.height);
            
            // Update UI
            wasmStatusEl.className = 'wasm-status ready';
            wasmStatusEl.textContent = '✅ Go Backend Ready';
            
            canvas.classList.remove('disabled');
            countryBtns.forEach(btn => btn.disabled = false);
            clearBtn.disabled = false;
            
            instructionTextEl.textContent = 'Select 2 countries, place soldiers, then train!';
            
            // Show mode explanation
            updateModeExplanation(0);
            
            logToConsole('✅ Neural Battlefield ready!', 'new');
            logToConsole('🎯 Phase 1: Single Neuron Binary Classification', 'info');
            
        } else {
            throw new Error('Go functions not found');
        }
        
    } catch (err) {
        console.error('WASM Error:', err);
        
        wasmStatusEl.className = 'wasm-status error';
        wasmStatusEl.textContent = '❌ Failed to load Go Backend';
        
        instructionTextEl.textContent = 'Error loading backend. Check console.';
        
        logToConsole(`❌ WASM Error: ${err.message}`, 'error');
    }
}

// ============================================
// INITIALIZE
// ============================================

resizeCanvas();
initWasm();
