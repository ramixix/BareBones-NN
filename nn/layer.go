package nn

import (
	"fmt"
	"math"
	"math/rand"
)

// Layer represents a single layer of multiple neurons. Each neuron in the layer learns to recognize one class
type Layer struct {
	Neurons    []*Neuron // One neuron per class
	NumClasses int       // Number of output classes
}

// Ensure Layer implements Trainable interface
var _ Trainable = (*Layer)(nil)

// NewLayer creates a new layer with multiple neurons
func NewLayer(numClasses, inputSize int) *Layer {
	neurons := make([]*Neuron, numClasses)

	for i := 0; i < numClasses; i++ {
		weights := make([]float64, inputSize)
		for j := range weights {
			// Small random initialization
			weights[j] = (rand.Float64()*2 - 1) * 0.01
		}

		neurons[i] = &Neuron{
			Weights: weights,
			Bias:    (rand.Float64()*2 - 1) * 0.01,
		}
	}

	return &Layer{
		Neurons:    neurons,
		NumClasses: numClasses,
	}
}

func (l *Layer) Forward(inputs []float64) []float64 {
	// Step 1: Get raw outputs from each neuron
	rawOutputs := make([]float64, l.NumClasses)

	for i, neuron := range l.Neurons {
		// Calculate weighted sum: z = w·x + b
		z := neuron.Bias
		for j := range inputs {
			z += neuron.Weights[j] * inputs[j]
		}
		rawOutputs[i] = z
	}

	// Step 2: Apply Softmax to convert to probabilities
	probabilities := Softmax(rawOutputs)
	return probabilities
}

// Train performs one training step on a single example. Uses cross-entropy loss with softmax Math explanation:
// For multi-class classification:
//
//	targets = [1, 0, 0, 0, 0, 0] (one-hot for class 0)
//	outputs = [0.7, 0.1, 0.05, ...] (softmax probabilities)
//	Error for neuron i: error_i = target_i - output_i
//	Update: w_i = w_i + α · error_i · input
func (l *Layer) Train(inputs []float64, targets []float64, learningRate float64, optimizer Optimizer) float64 {
	outputs := l.Forward(inputs)

	totalError := 0.0

	for i, neuron := range l.Neurons {
		error := targets[i] - outputs[i]
		totalError += math.Abs(error)

		// Update weights with optimizer support
		for j := range neuron.Weights {
			gradient := error * inputs[j]

			if optimizer != nil {
				// Use optimizer (negate gradient to match standard convention: weight -= lr * grad)
				key := fmt.Sprintf("l0_n%d_w%d", i, j)
				neuron.Weights[j] = optimizer.UpdateWeight(key, neuron.Weights[j], -gradient, learningRate)
			} else {
				neuron.Weights[j] += learningRate * gradient
			}
		}

		// Update bias with optimizer support
		biasGradient := error
		if optimizer != nil {
			key := fmt.Sprintf("l0_n%d_bias", i)
			neuron.Bias = optimizer.UpdateWeight(key, neuron.Bias, -biasGradient, learningRate)
		} else {
			neuron.Bias += learningRate * biasGradient
		}
	}

	return totalError / float64(l.NumClasses)
}

func (l *Layer) GetAccuracy(dataset []TrainingData) float64 {
	if len(dataset) == 0 {
		return 0.0
	}

	correct := 0

	for _, data := range dataset {
		predictedClass := l.GetPredictedClass(data.Inputs)

		// Find target class (which index is 1 in one-hot encoding)
		targetClass := 0
		for i, target := range data.Targets {
			if target == 1.0 {
				targetClass = i
				break
			}
		}

		if predictedClass == targetClass {
			correct++
		}
	}
	return float64(correct) / float64(len(dataset))
}

// GetPredictedClass returns the predicted class index for given inputs
func (l *Layer) GetPredictedClass(inputs []float64) int {
	outputs := l.Forward(inputs)

	predictedClass := 0
	maxOutput := outputs[0]

	for i := 1; i < len(outputs); i++ {
		if outputs[i] > maxOutput {
			maxOutput = outputs[i]
			predictedClass = i
		}
	}
	return predictedClass
}

// GetDecisionBoundaries returns decision boundaries for visualization
// For multi-class, we return boundaries between each pair of classes
// Returns map of "class0_vs_class1" -> boundary coordinates
func (l *Layer) GetDecisionBoundaries(width, height float64, activeClasses []string) map[string]map[string]interface{} {
	boundaries := make(map[string]map[string]interface{})

	// For simplicity in Phase 2, we'll calculate boundaries between each adjacent class
	// More sophisticated visualization can be added later

	// This is a simplified version - will be enhanced for better visualization
	for i := 0; i < len(activeClasses)-1; i++ {
		class0Idx := GetCountryIndex(activeClasses[i])
		class1Idx := GetCountryIndex(activeClasses[i+1])

		if class0Idx == -1 || class1Idx == -1 {
			continue
		}

		// Calculate boundary between these two neurons
		// Boundary is where: w0·x - w1·x = b1 - b0
		// Simplified for 2D

		// neuron0 := l.Neurons[class0Idx]
		// neuron1 := l.Neurons[class1Idx]

		// This is a placeholder - proper multi-class boundaries need more sophisticated approach
		// For now, we'll just store neuron weights for each class
		key := fmt.Sprintf("%s_vs_%s", activeClasses[i], activeClasses[i+1])
		boundaries[key] = map[string]interface{}{
			"class0": activeClasses[i],
			"class1": activeClasses[i+1],
			// We'll enhance visualization in the frontend
		}
	}

	return boundaries
}

func (l *Layer) PrintLayerInfo() {
	fmt.Printf("=== Layer Info ===\n")
	fmt.Printf("Number of neurons: %d\n", l.NumClasses)
	for i, neuron := range l.Neurons {
		fmt.Printf("Neuron %d: Weights=[%.4f, %.4f], Bias=%.4f\n",
			i, neuron.Weights[0], neuron.Weights[1], neuron.Bias)
	}
	fmt.Printf("==================\n")
}
