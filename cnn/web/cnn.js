// web/cnn.js

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
let isDrawing = false;
let lastX = 0;
let lastY = 0;

// Initialize canvas
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = 'black';
ctx.lineWidth = 20;
ctx.lineCap = 'round';
ctx.lineJoin = 'round';

// Drawing event handlers
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing);

// Touch support
canvas.addEventListener('touchstart', (e) => {
    e.preventDefault();
    const touch = e.touches[0];
    const rect = canvas.getBoundingClientRect();
    lastX = touch.clientX - rect.left;
    lastY = touch.clientY - rect.top;
    isDrawing = true;
});

canvas.addEventListener('touchmove', (e) => {
    e.preventDefault();
    if (!isDrawing) return;
    const touch = e.touches[0];
    const rect = canvas.getBoundingClientRect();
    const x = touch.clientX - rect.left;
    const y = touch.clientY - rect.top;
    
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(x, y);
    ctx.stroke();
    
    lastX = x;
    lastY = y;
});

canvas.addEventListener('touchend', () => {
    isDrawing = false;
});

function startDrawing(e) {
    isDrawing = true;
    [lastX, lastY] = [e.offsetX, e.offsetY];
}

function draw(e) {
    if (!isDrawing) return;
    
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(e.offsetX, e.offsetY);
    ctx.stroke();
    
    [lastX, lastY] = [e.offsetX, e.offsetY];
}

function stopDrawing() {
    isDrawing = false;
}

function clearCanvas() {
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    document.getElementById('prediction').textContent = 'Draw a digit...';
    document.getElementById('probabilities').innerHTML = '';
    document.getElementById('activations').innerHTML = '';
}

// Convert canvas to 28x28 grayscale array
function getImageData() {
    // Create temporary 28x28 canvas
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 28;
    tempCanvas.height = 28;
    const tempCtx = tempCanvas.getContext('2d');
    
    // Draw scaled down version
    tempCtx.drawImage(canvas, 0, 0, 28, 28);
    
    // Get pixel data
    const imageData = tempCtx.getImageData(0, 0, 28, 28);
    const pixels = imageData.data;
    
    // Convert to grayscale and normalize
    const normalized = [];
    for (let i = 0; i < pixels.length; i += 4) {
        // Invert colors (our canvas has black on white, MNIST is white on black)
        const gray = 1 - (pixels[i] / 255);
        normalized.push(gray);
    }
    
    return normalized;
}

function predict() {
    const imageData = getImageData();
    console.log(imageData)
    // Call WASM function
    const result = predictDigit(imageData);
    
    if (result.error) {
        console.error('Prediction error:', result.error);
        alert('Error: ' + result.error);
        return;
    }
    
    // Display prediction
    document.getElementById('prediction').textContent = result.prediction;
    
    // Display probabilities
    const probContainer = document.getElementById('probabilities');
    probContainer.innerHTML = '';
    
    result.probabilities.forEach((prob, digit) => {
        const percentage = (prob * 100).toFixed(1);
        const barDiv = document.createElement('div');
        barDiv.className = 'prob-bar';
        barDiv.innerHTML = `
            <div class="prob-label">${digit}</div>
            <div class="prob-track">
                <div class="prob-fill" style="width: ${percentage}%">
                    ${percentage > 10 ? percentage + '%' : ''}
                </div>
            </div>
        `;
        probContainer.appendChild(barDiv);
    });
    
    // Show activation maps
    showActivationMaps(imageData);
}

function showActivationMaps(imageData) {
    try {
        const maps = getActivationMaps(imageData);

        const container = document.getElementById('activations');
        container.innerHTML = '';

        maps.forEach((map, index) => {
            const div = document.createElement('div');
            div.className = 'activation-viz';

            const canvas = document.createElement('canvas');
            canvas.className = 'activation-canvas';
            canvas.width = 26;
            canvas.height = 26;

            const ctx = canvas.getContext('2d');
            const imgData = ctx.createImageData(26, 26);

            // Normalize values
            let max = -Infinity;
            let min = Infinity;
            for (let i = 0; i < map.length; i++) {
                const v = map[i];
                if (v > max) max = v;
                if (v < min) min = v;
            }
            const range = max - min || 1;

            for (let i = 0; i < map.length; i++) {
                const normalized = (map[i] - min) / range;
                const value = Math.floor(normalized * 255);

                imgData.data[i * 4 + 0] = value;
                imgData.data[i * 4 + 1] = value;
                imgData.data[i * 4 + 2] = value;
                imgData.data[i * 4 + 3] = 255;
            }

            ctx.putImageData(imgData, 0, 0);

            const label = document.createElement('div');
            label.className = 'activation-label';
            label.textContent = `Filter ${index + 1}`;

            div.appendChild(canvas);
            div.appendChild(label);
            container.appendChild(div);
        });
    } catch (err) {
        console.error('Error showing activation maps:', err);
    }
}


function showFilters() {
    try {
        const flat = getFilterVisualization(); // Float64Array(72)
        console.log(flat);

        const container = document.getElementById('filters');
        container.innerHTML = '';

        const FILTER_COUNT = 8;
        const KERNEL_SIZE = 3;
        const VALUES_PER_FILTER = KERNEL_SIZE * KERNEL_SIZE; // 9

        for (let f = 0; f < FILTER_COUNT; f++) {
            const div = document.createElement('div');
            div.className = 'filter-viz';

            const canvas = document.createElement('canvas');
            canvas.className = 'filter-canvas';
            canvas.width = KERNEL_SIZE;
            canvas.height = KERNEL_SIZE;

            const ctx = canvas.getContext('2d');
            const imageData = ctx.createImageData(KERNEL_SIZE, KERNEL_SIZE);

            // 🔑 Extract this filter from the flat array
            const offset = f * VALUES_PER_FILTER;
            const filter = flat.slice(offset, offset + VALUES_PER_FILTER);

            // Normalize
            const max = Math.max(...filter);
            const min = Math.min(...filter);
            const range = max - min || 1;

            for (let i = 0; i < VALUES_PER_FILTER; i++) {
                const value = Math.floor(((filter[i] - min) / range) * 255);

                imageData.data[i * 4 + 0] = value;
                imageData.data[i * 4 + 1] = value;
                imageData.data[i * 4 + 2] = value;
                imageData.data[i * 4 + 3] = 255;
            }

            ctx.putImageData(imageData, 0, 0);

            const label = document.createElement('div');
            label.className = 'filter-label';
            label.textContent = `Filter ${f + 1}`;

            div.appendChild(canvas);
            div.appendChild(label);
            container.appendChild(div);
        }
    } catch (err) {
        console.error('Error showing filters:', err);
    }
}

// Load WASM and model
async function init() {
    const statusEl = document.getElementById('status');
    
    try {
        statusEl.textContent = 'Loading WebAssembly module...';
        statusEl.className = 'status loading';
        
        const go = new Go();
        const result = await WebAssembly.instantiateStreaming(
            fetch('main.wasm'),
            go.importObject
        );
        
        go.run(result.instance);
        
        statusEl.textContent = 'Loading model weights...';
        
        // Load model weights - adjust path based on your directory structure
        const response = await fetch('../models/cnn_mnist.json');
        
        if (!response.ok) {
            throw new Error(`Failed to load model: ${response.status} ${response.statusText}`);
        }
        
        const weightsText = await response.text();
        
        // Call WASM function to load model
        const loadResult = loadModel(weightsText);
        
        if (loadResult.includes('Error')) {
            throw new Error(loadResult);
        }
        
        console.log(loadResult);
        
        // Show filters
        showFilters();
        
        // Update status
        statusEl.textContent = '✓ Model loaded! Draw a digit to get started.';
        statusEl.className = 'status ready';
        
    } catch (err) {
        console.error('Failed to load:', err);
        statusEl.textContent = '✗ Failed to load model: ' + err.message;
        statusEl.className = 'status error';
        
        // Show helpful error message
        if (err.message.includes('Failed to load model')) {
            statusEl.textContent += '\n\nMake sure models/cnn_mnist.json exists. Run training first!';
        }
    }
}

// Start initialization when page loads
init();