package nn

import (
	"fmt"
	"math"
	"math/rand"
	"time"
)

// Neuron - single perceptron for binary classification
type Neuron struct {
	Weights []float64
	Bias    float64
}

// Ensure Neuron implements Trainable. it performs a compile-time check to ensure that the Neuron struct implements the Trainable interface.
var _ Trainable = (*Neuron)(nil)

func NewNeuron(inputSize int) *Neuron {
	rand.Seed(time.Now().UnixNano())

	// He initialization: scale = sqrt(2 / inputSize)
	// This helps prevent vanishing/exploding gradients with ReLU
	// 	With deep networks and ReLU:
	// - Random [-1, 1]: Gradients explode or vanish
	// - `He` initialization: Keeps gradients stable
	scale := math.Sqrt(2.0 / float64(inputSize))

	weights := make([]float64, inputSize)
	for i := range inputSize {
		// rand.Float64() returns [0, 1)
		// Multiply by 2 to get [0, 2)
		// Subtract 1 to get [-1, 1)
		weights[i] = (rand.Float64()*2 - 1) * scale
	}

	bias := rand.Float64()*2 - 1

	return &Neuron{Weights: weights, Bias: bias}
}

func (n *Neuron) Forward(inputs []float64) []float64 {
	net := n.GetWeightSum(inputs)

	if net >= 0.0 {
		return []float64{1.0}
	}
	return []float64{0.0}
}

func (n *Neuron) GetWeightSum(inputs []float64) float64 {
	net := n.Bias
	for i := range inputs {
		net += n.Weights[i] * inputs[i]
	}
	return net
}

func (n *Neuron) GetNeuronInfo() {
	fmt.Println("=======Neuron Info============")
	fmt.Printf("Weights: %v\n", n.Weights)
	fmt.Printf("Bias: %.4f\n", n.Bias)

}

func (n *Neuron) TestPrediction(x, y float64) {
	inputs := []float64{x, y}
	net := n.GetWeightSum(inputs)
	output := n.Forward(inputs)

	fmt.Printf("Tested Inputs : %.0f  %.0f\n", x, y)
	fmt.Printf("Weighted Sum (net/z): %.4f\n", net)
	fmt.Printf("Output : %.4f\n", output)
}

func (n *Neuron) Train(inputs []float64, target []float64, learningRate float64, optimizer Optimizer) float64 {
	prediction := n.Forward(inputs)
	err := target[0] - prediction[0]
	fmt.Printf("Inputs: %v, target: %f , prediction: %f , error: %f | weights : %v\n", inputs, target[0], prediction[0], err, n.Weights)
	if err != 0.0 {
		for i := range n.Weights {
			gradient := err * inputs[i]

			if optimizer != nil {
				// Use optimizer (negate gradient to match standard convention: weight -= lr * grad)
				key := fmt.Sprintf("n0_w%d", i)
				n.Weights[i] = optimizer.UpdateWeight(key, n.Weights[i], -gradient, learningRate)
			} else {
				// Standard gradient descent
				n.Weights[i] += learningRate * gradient
			}
		}

		// Update bias
		biasGradient := err
		if optimizer != nil {
			key := "n0_bias"
			n.Bias = optimizer.UpdateWeight(key, n.Bias, -biasGradient, learningRate)
		} else {
			n.Bias += learningRate * biasGradient
		}
	}

	return err
}

func (n *Neuron) GetAccuracy(dataset []TrainingData) float64 {
	if len(dataset) == 0 {
		return 0.0
	}

	correct := 0
	for _, data := range dataset {
		prediction := n.Forward(data.Inputs)
		fmt.Printf("Accuracy ===> Inputs: %v, target: %f , prediction: %f , error: %f | weights : %v\n", data.Inputs, data.Targets[0], prediction, data.Targets[0]-prediction[0], n.Weights)
		if data.Targets[0] == prediction[0] {
			correct += 1
		}
	}
	fmt.Printf("accuracy count %d\n", correct)
	return float64(correct) / float64(len(dataset))
}

func (n *Neuron) GetDecisionBoundary(width, height float64) (x1, y1, x2, y2 float64) {
	w1, w2, b := n.Weights[0], n.Weights[1], n.Bias

	// Handle vertical line case (w2 = 0)
	if w2 == 0 {
		// Line is vertical at x = -b/w1
		xPos := -b / w1
		return xPos * width, 0, xPos * width, height
	}

	// Calculate y for x=0 (left edge) in normalized space [0,1]
	x1 = 0
	y1 = -(w1*x1 + b) / w2

	// Calculate y for x=1 (right edge) in normalized space
	x2 = 1.0
	y2 = -(w1*x2 + b) / w2

	// Convert from normalized [0,1] to pixel space
	return x1 * width, y1 * height, x2 * width, y2 * height
}
