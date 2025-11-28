package nn

import (
	"fmt"
	"math"
	"testing"
)

// Add to network_test.go or create new file
func TestNetworkFixedForward(t *testing.T) {
	arch := []int{2, 3, 2}
	net := NewNetwork(arch, ReLUActivation)

	inputs := []float64{1.0, 1.0}
	outputs := net.Forward(inputs)

	fmt.Printf("Inputs: %v\n", inputs)
	fmt.Printf("Outputs: %v\n", outputs)

	// Check outputs sum to 1 (Softmax property)
	sum := 0.0
	for _, out := range outputs {
		sum += out
	}

	if math.Abs(sum-1.0) > 0.001 {
		t.Errorf("Softmax outputs should sum to 1.0, got %.4f", sum)
	}
}

func TestNetworkXOR(t *testing.T) {
	dataset := []TrainingData{
		{Inputs: []float64{0, 0}, Targets: []float64{1, 0}, Label: "0"},
		{Inputs: []float64{0, 1}, Targets: []float64{0, 1}, Label: "1"},
		{Inputs: []float64{1, 0}, Targets: []float64{0, 1}, Label: "1"},
		{Inputs: []float64{1, 1}, Targets: []float64{1, 0}, Label: "0"},
	}

	arch := []int{2, 4, 2}
	net := NewNetwork(arch, ReLUActivation)

	fmt.Printf("Initial accuracy: %.1f%%\n", net.GetAccuracy(dataset)*100)

	config := TrainingConfig{
		EpochNum:     1000,
		LearningRate: 0.1,
	}

	TrainBatch(net, dataset, config)

	finalAcc := net.GetAccuracy(dataset)
	fmt.Printf("Final accuracy: %.1f%%\n", finalAcc*100)

	if finalAcc < 0.9 {
		t.Errorf("Should reach >90%% on XOR, got %.1f%%", finalAcc*100)
	}
}
