package cnn

import (
	"barebones-nn/nn"
	"encoding/json"
	"fmt"
	"math"
	"os"
)

type CNNNetwork struct {
	// CNN feature extractor
	Conv1 *Conv2DLayer
	Pool1 *MaxPool2DLayer
	Conv2 *Conv2DLayer
	Pool2 *MaxPool2DLayer

	// Fully connected classifier (your existing NN)
	FC *nn.Network

	// Cached shape for unflatten
	FeatureChannels int
	FeatureHeight   int
	FeatureWidth    int
}

// NewCNNNetwork creates a CNN + FC classifier for MNIST
func NewCNNNetwork() *CNNNetwork {
	/*
		Input: 28x28x1
		Conv1: 3x3, 8  -> 26x26x8
		Pool1: 2x2     -> 13x13x8
		Conv2: 3x3, 16 -> 11x11x16
		Pool2: 2x2     -> 5x5x16
		Flatten: 400
		FC: 400 -> 128 -> 10
	*/

	conv1 := NewConv2DLayer(1, 8, 3, 1, 0)
	pool1 := NewMaxPool2DLayer(2, 2)
	conv2 := NewConv2DLayer(8, 16, 3, 1, 0)
	pool2 := NewMaxPool2DLayer(2, 2)

	// FC architecture using your existing implementation
	fc := nn.NewNetwork([]int{400, 128, 10}, nn.ReLUActivation, nn.TaskClassification)

	return &CNNNetwork{
		Conv1:           conv1,
		Pool1:           pool1,
		Conv2:           conv2,
		Pool2:           pool2,
		FC:              fc,
		FeatureChannels: 16,
		FeatureHeight:   5,
		FeatureWidth:    5,
	}
}

// Forward pass
func (cnn *CNNNetwork) Forward(input *Tensor4D) []float64 {
	x := cnn.Conv1.Forward(input)
	x = cnn.Pool1.Forward(x)
	x = cnn.Conv2.Forward(x)
	x = cnn.Pool2.Forward(x)

	flattened := Flatten(x)

	return cnn.FC.Forward(flattened.Data)
}

// Backward pass
func (cnn *CNNNetwork) Backward(input *Tensor4D, target []float64, learningRate float64, optimizer nn.Optimizer) {
	// ===== Forward CNN =====
	x := cnn.Conv1.Forward(input)
	x = cnn.Pool1.Forward(x)
	x = cnn.Conv2.Forward(x)
	x = cnn.Pool2.Forward(x)

	flat := Flatten(x)

	// ===== Backward FC =====
	dFlat := cnn.FC.InputGradient(flat.Data, target)

	// Update FC weights
	cnn.FC.Train(flat.Data, target, learningRate, optimizer)

	// ===== Unflatten gradient =====
	dTensor := NewTensor4D(
		1,
		cnn.FeatureChannels,
		cnn.FeatureHeight,
		cnn.FeatureWidth,
	)
	copy(dTensor.Data, dFlat)

	// ===== Backward CNN =====
	d := cnn.Pool2.Backward(dTensor)
	d = cnn.Conv2.Backward(d)
	d = cnn.Pool1.Backward(d)
	_ = cnn.Conv1.Backward(d)
}

// Train the network
func (cnn *CNNNetwork) Train(
	images [][]float64,
	labels []int,
	epochs int,
	learningRate float64,
	optimizer nn.Optimizer,
) {
	numSamples := len(images)

	for epoch := 0; epoch < epochs; epoch++ {
		totalLoss := 0.0
		correct := 0

		for i := 0; i < numSamples; i++ {
			input := NewTensor4D(1, 1, 28, 28)
			copy(input.Data, images[i])

			target := make([]float64, 10)
			target[labels[i]] = 1.0

			// Forward
			output := cnn.Forward(input)

			// Loss
			loss := -math.Log(output[labels[i]] + 1e-10)
			totalLoss += loss

			if argmax(output) == labels[i] {
				correct++
			}

			// Backward
			cnn.Backward(input, target, learningRate, optimizer)
		}

		accuracy := float64(correct) / float64(numSamples) * 100
		fmt.Printf(
			"Epoch %d/%d - Loss: %.4f - Accuracy: %.2f%%\n",
			epoch+1, epochs,
			totalLoss/float64(numSamples),
			accuracy,
		)
	}
}

// Predict
func (cnn *CNNNetwork) Predict(image []float64) int {
	input := NewTensor4D(1, 1, 28, 28)
	copy(input.Data, image)
	output := cnn.Forward(input)
	return argmax(output)
}

// Helper
func argmax(x []float64) int {
	maxIdx := 0
	maxVal := x[0]
	for i := 1; i < len(x); i++ {
		if x[i] > maxVal {
			maxVal = x[i]
			maxIdx = i
		}
	}
	return maxIdx
}

// ===========================
// =======================
// Serialization structs
// =======================

type CNNModelSnapshot struct {
	Conv1 ConvLayerSnapshot `json:"conv1"`
	Conv2 ConvLayerSnapshot `json:"conv2"`
	FC    FCNetworkSnapshot `json:"fc"`
}

type ConvLayerSnapshot struct {
	Filters []float64 `json:"filters"`
	Biases  []float64 `json:"biases"`
}

type FCNetworkSnapshot struct {
	Layers []FCLayerSnapshot `json:"layers"`
}

type FCLayerSnapshot struct {
	Neurons []FCNeuronSnapshot `json:"neurons"`
}

type FCNeuronSnapshot struct {
	Weights []float64 `json:"weights"`
	Bias    float64   `json:"bias"`
}

// Save saves all CNN + FC parameters to a JSON file
func (cnn *CNNNetwork) Save(path string) error {
	snapshot := CNNModelSnapshot{
		Conv1: ConvLayerSnapshot{
			Filters: append([]float64{}, cnn.Conv1.Filters...),
			Biases:  append([]float64{}, cnn.Conv1.Biases...),
		},
		Conv2: ConvLayerSnapshot{
			Filters: append([]float64{}, cnn.Conv2.Filters...),
			Biases:  append([]float64{}, cnn.Conv2.Biases...),
		},
		FC: FCNetworkSnapshot{
			Layers: make([]FCLayerSnapshot, len(cnn.FC.Layers)),
		},
	}

	// Save FC layers
	for li, layer := range cnn.FC.Layers {
		layerSnap := FCLayerSnapshot{
			Neurons: make([]FCNeuronSnapshot, len(layer.Neurons)),
		}

		for ni, neuron := range layer.Neurons {
			layerSnap.Neurons[ni] = FCNeuronSnapshot{
				Weights: append([]float64{}, neuron.Weights...),
				Bias:    neuron.Bias,
			}
		}
		snapshot.FC.Layers[li] = layerSnap
	}

	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	return encoder.Encode(snapshot)
}
