package nn

import (
	"fmt"
	"math/rand"
	"time"
)

type Neuron struct {
	Weights []float64
	Bias    float64
}

func NewNeuron(inputSize int) *Neuron {
	weights := make([]float64, inputSize)

	rand.Seed(time.Now().UnixNano())

	for i := range inputSize {
		// rand.Float64() returns [0, 1)
		// Multiply by 2 to get [0, 2)
		// Subtract 1 to get [-1, 1)
		weights[i] = rand.Float64()*2 - 1
	}

	bias := rand.Float64()

	return &Neuron{Weights: weights, Bias: bias}
}

func (n *Neuron) Forward(inputs []float64) (float64, float64) {
	var sum float64
	for i := range inputs {
		sum += n.Weights[i] * inputs[i]
	}
	sum += n.Bias

	if sum >= 0.0 {
		return 1.0, sum
	}
	return 0.0, sum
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
