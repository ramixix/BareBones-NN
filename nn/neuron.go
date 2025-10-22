package nn

import (
	"fmt"
	"math/rand"
	"time"
)

// Neuron - single perceptron for binary classification
type Neuron struct {
	Weights []float64
	Bias    float64
}

// Ensure Neuron implements Trainable
var _ Trainable = (*Neuron)(nil)

func NewNeuron(inputSize int) *Neuron {
	weights := make([]float64, inputSize)

	rand.Seed(time.Now().UnixNano())

	for i := range inputSize {
		// rand.Float64() returns [0, 1)
		// Multiply by 2 to get [0, 2)
		// Subtract 1 to get [-1, 1)
		weights[i] = rand.Float64()*2 - 1
	}

	bias := rand.Float64()*2 - 1

	return &Neuron{Weights: weights, Bias: bias}
}

func (n *Neuron) Forward(inputs []float64) (float64, float64) {
	var net float64
	for i := range inputs {
		net += n.Weights[i] * inputs[i]
	}
	net += n.Bias

	if net >= 0.0 {
		return 1.0, net
	}
	return 0.0, net
}

func (n *Neuron) GetNeuronInfo() {
	fmt.Println("=======Neuron Info============")
	fmt.Printf("Weights: %v\n", n.Weights)
	fmt.Printf("Bias: %.4f\n", n.Bias)

}

func (n *Neuron) TestPrediction(x, y float64) {
	inputs := []float64{x, y}
	output, net := n.Forward(inputs)

	fmt.Printf("Tested Inputs : %.0f  %.0f\n", x, y)
	fmt.Printf("Weighted Sum (net/z): %.4f\n", net)
	fmt.Printf("Output : %.4f\n", output)
}

func (n *Neuron) Train(inputs []float64, target float64, learningRate float64) float64 {
	prediction, net := n.Forward(inputs)
	err := target - prediction
	fmt.Printf("Inputs: %v, target: %f  net: %f, prediction: %f , error: %f | weights : %v\n", inputs, target, net, prediction, err, n.Weights)
	if err != 0.0 {
		for i := range n.Weights {
			n.Weights[i] += (learningRate * err * inputs[i])
		}
		n.Bias += learningRate * err
	}

	return err
}

func (n *Neuron) TrainBatch(dataset []TrainingData, epochs int, learningRate float64) []float64 {
	// Store accuracy after each epoch (for plotting learning curve)
	accuracyHistory := make([]float64, epochs)

	// Train for specified number of epochs
	for epoch := 0; epoch < epochs; epoch++ {
		for _, data := range dataset {
			fmt.Printf("Epoch number : %d\t", epoch)
			n.Train(data.Inputs, data.Target, learningRate)
		}

		// Calculate accuracy for this epoch
		// accuracy = correct / total
		accuracyHistory[epoch] = n.GetAccuracy(dataset)
	}

	return accuracyHistory
}

func (n *Neuron) GetAccuracy(dataset []TrainingData) float64 {
	if len(dataset) == 0 {
		return 0.0
	}

	correct := 0
	for _, data := range dataset {
		prediction, net := n.Forward(data.Inputs)
		fmt.Printf("Accuracy ===> Inputs: %v, target: %f  net: %f, prediction: %f , error: %f | weights : %v\n", data.Inputs, data.Target, net, prediction, data.Target-prediction, n.Weights)
		if data.Target == prediction {
			correct += 1
		}
	}
	fmt.Printf("accuracy count %d\n", correct)
	return float64(correct) / float64(len(dataset))
}
