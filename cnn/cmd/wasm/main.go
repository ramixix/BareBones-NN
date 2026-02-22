// cmd/wasm/main.go
//go:build js && wasm

package main

import (
	"barebones-nn/cnn"
	"encoding/json"
	"syscall/js"
)

var network *cnn.CNNNetwork

func main() {
	done := make(chan struct{})

	// Initialize network
	network = cnn.NewCNNNetwork()

	// Register JavaScript functions
	js.Global().Set("loadModel", js.FuncOf(loadModel))
	js.Global().Set("predictDigit", js.FuncOf(predictDigit))
	js.Global().Set("getFilterVisualization", js.FuncOf(getFilterVisualization))
	js.Global().Set("getActivationMaps", js.FuncOf(getActivationMaps))

	println("CNN WebAssembly module loaded!")
	<-done
}

// loadModel loads pre-trained weights from JSON
func loadModel(this js.Value, args []js.Value) interface{} {
	if len(args) != 1 {
		return "Error: expected 1 argument (weights JSON)"
	}

	weightsJSON := args[0].String()

	var snapshot cnn.CNNModelSnapshot
	if err := json.Unmarshal([]byte(weightsJSON), &snapshot); err != nil {
		return "Error parsing JSON: " + err.Error()
	}

	// Load Conv1 weights
	if len(snapshot.Conv1.Filters) != len(network.Conv1.Filters) {
		return "Error: Conv1 filters size mismatch"
	}
	copy(network.Conv1.Filters, snapshot.Conv1.Filters)
	copy(network.Conv1.Biases, snapshot.Conv1.Biases)

	// Load Conv2 weights
	if len(snapshot.Conv2.Filters) != len(network.Conv2.Filters) {
		return "Error: Conv2 filters size mismatch"
	}
	copy(network.Conv2.Filters, snapshot.Conv2.Filters)
	copy(network.Conv2.Biases, snapshot.Conv2.Biases)

	// Load FC layers (your nn.Network structure)
	if len(snapshot.FC.Layers) != len(network.FC.Layers) {
		return "Error: FC layers count mismatch"
	}

	for layerIdx, layerSnap := range snapshot.FC.Layers {
		fcLayer := network.FC.Layers[layerIdx]

		if len(layerSnap.Neurons) != len(fcLayer.Neurons) {
			return "Error: Neuron count mismatch in layer " + string(rune(layerIdx))
		}

		for neuronIdx, neuronSnap := range layerSnap.Neurons {
			neuron := fcLayer.Neurons[neuronIdx]

			if len(neuronSnap.Weights) != len(neuron.Weights) {
				return "Error: Weight count mismatch"
			}

			copy(neuron.Weights, neuronSnap.Weights)
			neuron.Bias = neuronSnap.Bias
		}
	}

	return "Model loaded successfully"
}

// predictDigit predicts a digit from 28x28 image data
func predictDigit(this js.Value, args []js.Value) interface{} {
	if len(args) != 1 {
		return js.ValueOf(map[string]interface{}{
			"error": "Expected 1 argument (image data array)",
		})
	}

	jsArray := args[0]
	if jsArray.Length() != 784 {
		return js.ValueOf(map[string]interface{}{
			"error": "Expected 784 pixels (28x28)",
		})
	}

	// Convert JS array → Go slice
	imageData := make([]float64, 784)
	for i := 0; i < 784; i++ {
		imageData[i] = jsArray.Index(i).Float()
	}

	// Forward pass
	input := cnn.NewTensor4D(1, 1, 28, 28)
	copy(input.Data, imageData)

	output := network.Forward(input) // []float64 length 10

	// Convert probabilities → Float64Array
	jsProbs := js.Global().Get("Float64Array").New(len(output))
	for i, v := range output {
		jsProbs.SetIndex(i, v)
	}

	// Build result object
	result := js.Global().Get("Object").New()
	result.Set("prediction", argmax(output))
	result.Set("probabilities", jsProbs)

	return result
}

// getFilterVisualization returns Conv1 filters for visualization
func getFilterVisualization(this js.Value, args []js.Value) interface{} {
	// Conv1 has 8 filters, each 3x3x1 (1 input channel)
	// Filters are stored as [OutChannels][InChannels][KernelH][KernelW]
	// For Conv1: [8][1][3][3] = 72 values total

	filters := make([]float64, 8*3*3)
	for i := 0; i < 8*3*3; i++ {
		filters[i] = network.Conv1.Filters[i]
	}

	jsArray := js.Global().Get("Float64Array").New(len(filters))
	for i, val := range filters {
		jsArray.SetIndex(i, val)
	}
	return jsArray
}

func getActivationMaps(this js.Value, args []js.Value) interface{} {
	if len(args) != 1 {
		return js.ValueOf(map[string]interface{}{
			"error": "Expected 1 argument (image data array)",
		})
	}

	jsArray := args[0]
	if jsArray.Length() != 784 {
		return js.ValueOf(map[string]interface{}{
			"error": "Expected 784 pixels (28x28)",
		})
	}

	// Convert JS array → Go slice
	imageData := make([]float64, 784)
	for i := 0; i < 784; i++ {
		imageData[i] = jsArray.Index(i).Float()
	}

	// Run Conv1
	input := cnn.NewTensor4D(1, 1, 28, 28)
	copy(input.Data, imageData)
	conv1Out := network.Conv1.Forward(input)

	// Create JS Array (length = 8 filters)
	jsMaps := js.Global().Get("Array").New(8)

	for c := 0; c < 8; c++ {
		// Each activation map = 26*26
		jsMap := js.Global().Get("Float64Array").New(26 * 26)

		idx := 0
		for h := 0; h < 26; h++ {
			for w := 0; w < 26; w++ {
				val := conv1Out.AtUnsafe(0, c, h, w)
				jsMap.SetIndex(idx, val)
				idx++
			}
		}

		jsMaps.SetIndex(c, jsMap)
	}

	return jsMaps
}

func argmax(x []float64) int {
	maxIdx := 0
	maxVal := x[0]
	for i, v := range x {
		if v > maxVal {
			maxVal = v
			maxIdx = i
		}
	}
	return maxIdx
}
