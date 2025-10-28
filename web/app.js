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

// State
let wasmReady = false;
let neuronTrained = false;
let decisionBoundary = null;
let currentCountry = 'usa';
let currentMode = 0; // 0=SingleNeuron, 1=SingleLayer, 2=DeepNetwork
let soldiers = [];
let selectedCountries = new Set();
let worldMapImg = null;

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
    
    // Update Go backend
    if (wasmReady) {
        goSetMode(newMode);
        logToConsole(`🔧 Mode changed to: ${modeExplanations[newMode].title}`, 'info');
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
    
    // Update train button state
    if (wasmReady && selectedCountries.size === 2) {
        trainBtn.disabled = false;
    } else {
        trainBtn.disabled = true;
    }
}

function checkCountryLimit() {
    // In single neuron mode, disable countries after 2 are selected
    if (currentMode === 0 && selectedCountries.size >= 2) {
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

function redrawCanvas() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Draw world map
    if (worldMapImg && worldMapImg.complete) {
        ctx.drawImage(worldMapImg, 0, 0, canvas.width, canvas.height);
    }
    
    // Draw colored regions if trained
    if (neuronTrained && colorRegionsCheck.checked && decisionBoundary) {
        drawColoredRegions();
    }
    
    // Draw decision boundary if trained
    if (neuronTrained && showBoundaryCheck.checked && decisionBoundary) {
        drawDecisionBoundary();
    }
    
    // Draw all soldiers
    soldiers.forEach(soldier => {
        drawSoldier(soldier.x, soldier.y, soldier.country);
    });
    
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
    
    // Add soldier
    soldiers.push({ x, y, country: currentCountry });
    selectedCountries.add(currentCountry);
    
    // Send to Go
    try {
        goAddSoldier(x, y, currentCountry);
    } catch (err) {
        logToConsole(`❌ Error: ${err.message}`, 'error');
    }
    
    checkCountryLimit();
    redrawCanvas();
});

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

// Train button
trainBtn.addEventListener('click', async () => {
    if (!wasmReady) return;
    
    if (selectedCountries.size !== 2) {
        logToConsole('⚠️ Need exactly 2 countries for binary classification!', 'warning');
        return;
    }
    
    // Disable button
    trainBtn.disabled = true;
    trainBtn.textContent = '⏳ Training...';
    statusValue.textContent = 'Training...';
    trainingStats.style.display = 'grid';
    
    logToConsole('🎓 Starting training...', 'info');
    
    try {
        // Prepare data
        const countriesArray = Array.from(selectedCountries);
        const dataCount = goPrepareTrainingData(countriesArray[0], countriesArray[1]);
        
        if (dataCount === 0) {
            throw new Error('No training data prepared');
        }
        
        // Train
        const epochs = parseInt(epochsSlider.value);
        const learningRate = parseFloat(learningRateSlider.value);
        
        const accuracyHistory = goTrainNeuron(epochs, learningRate);
        const finalAccuracy = accuracyHistory[accuracyHistory.length - 1];
        
        // Get decision boundary
        decisionBoundary = goGetDecisionBoundary(canvas.width, canvas.height);
        
        // Update UI
        neuronTrained = true;
        accuracyValue.textContent = finalAccuracy.toFixed(1) + '%';
        statusValue.textContent = finalAccuracy >= 95 ? '✅ Excellent' : '⚠️ Needs improvement';
        statusValue.style.color = finalAccuracy >= 95 ? '#4caf50' : '#ffc107';
        
        logToConsole(`✅ Training complete! Accuracy: ${finalAccuracy.toFixed(1)}%`, 'new');
        
        // Redraw with boundary
        redrawCanvas();
        
    } catch (err) {
        logToConsole(`❌ Training error: ${err.message}`, 'error');
        statusValue.textContent = '❌ Failed';
    }
    
    trainBtn.disabled = false;
    trainBtn.textContent = '🎓 Train Neural Network';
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
