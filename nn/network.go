package nn

import (
	"fmt"
	"math"
)

type Network struct {
	Layers       []*FcLayer
	Architecture []int
}

type FcLayer struct {
	Neurons            []*Neuron
	NeuronNum          int
	ActivationFunc     ActivationFunction
	ActivationFuncName string
	// Cache for backpropagation
	LastInputs      []float64 // Input to this layer (needed for weight updates)
	LastOutputs     []float64 // Output from this layer (before activation)
	LastActivations []float64 // Output after activation
}

var _ Trainable = (*Network)(nil)

// NewNetwork creates a new multi-layer network
// Parameters:
//   - architecture: [inputSize, hidden1Size, hidden2Size, ..., outputSize]
//   - hiddenActivation: activation for hidden layers (typically ReLU)
func NewNetwork(architecture []int, hiddneAcitivationFunc ActivationType) *Network {
	if len(architecture) < 2 {
		fmt.Println("Network must at least have an input and an output layer!")
		return nil
	}

	numLayers := len(architecture) - 1
	layers := make([]*FcLayer, numLayers)

	fmt.Printf("\n🧠 Creating Deep Network:\n")
	fmt.Printf("   Architecture: %v\n", architecture)

	for i := 0; i < numLayers; i++ {
		inputSize := architecture[i]
		outputSize := architecture[i+1]

		isOutputLayer := i == (numLayers - 1)

		var activation ActivationFunction
		var activationName string

		if isOutputLayer {
			// Output layer always uses Softmax (for multi-class). Apply Softmax separately
			activation = nil
			activationName = "Softmax"
			fmt.Printf("   Layer %d: %d → %d neurons (Output, Softmax)\n", i, inputSize, outputSize)
		} else {
			activation = GetActivationFunction(hiddneAcitivationFunc)
			activationName = GetActivationName(hiddneAcitivationFunc)
			fmt.Printf("   Layer %d: %d → %d neurons (Hidden, %s)\n", i, inputSize, outputSize, activationName)
		}

		layers[i] = NewFcLayer(inputSize, outputSize, activation, activationName)

	}

	return &Network{Layers: layers, Architecture: architecture}
}

// NewFcLayer creates a single fully connected layer
func NewFcLayer(inputSize int, outputSize int, activationFunc ActivationFunction, activationFuncName string) *FcLayer {
	neurons := make([]*Neuron, outputSize)

	for neuronNum := range outputSize {
		neurons[neuronNum] = NewNeuron(inputSize)
	}

	layer := FcLayer{Neurons: neurons, NeuronNum: outputSize, ActivationFunc: activationFunc, ActivationFuncName: activationFuncName,
		LastInputs: make([]float64, inputSize), LastOutputs: make([]float64, outputSize), LastActivations: make([]float64, outputSize)}

	return &layer
}

// Forward propagates input through the entire network
func (net *Network) Forward(inputs []float64) []float64 {
	current := inputs

	for i, layer := range net.Layers {
		current = layer.Forward(current)
		if i == len(net.Layers)-1 {
			current = Softmax(current)
		}
	}

	return current
}

// Forward for a single layer
func (fcl *FcLayer) Forward(inputs []float64) []float64 {
	copy(fcl.LastInputs, inputs)

	for i, neuron := range fcl.Neurons {
		net := neuron.GetWeightSum(inputs)

		fcl.LastOutputs[i] = net

		// Apply activation function (if not output layer)
		if fcl.ActivationFunc != nil {
			fcl.LastActivations[i] = fcl.ActivationFunc(net)
		} else {
			fcl.LastActivations[i] = net
		}
	}
	return fcl.LastActivations
}

// Train performs one training step using backpropagation
func (net *Network) Train(inputs []float64, targets []float64, learningRage float64, optimizer Optimizer) float64 {

	// Foward pass
	outputs := net.Forward(inputs)

	// backprogation
	// start from output layer
	layerErrors := make([][]float64, len(net.Layers))
	outputErrors := make([]float64, len(outputs))
	totalErr := 0.0

	for i := range outputs {
		outputErrors[i] = outputs[i] - targets[i]
		totalErr += math.Abs(outputErrors[i])
	}
	layerErrors[len(net.Layers)-1] = outputErrors

	// Backpropagate through hidden layers
	for l := len(net.Layers) - 2; l >= 0; l-- {
		currentLayer := net.Layers[l]
		nextLayer := net.Layers[l+1]
		nextError := layerErrors[l+1]

		// error of current layer = for each nueron, -> next layer errors (N = neuron number) * current neuron weights * derivaive of current neuron activation function (since Activation function is applied on layer based all neuron apply that activation function)
		currentErrors := make([]float64, len(currentLayer.Neurons))
		for currentNeuronIndex := 0; currentNeuronIndex < len(currentLayer.Neurons); currentNeuronIndex++ {
			// calculate error for current neuron
			errorSum := 0.0
			for nextNeuronIndex := 0; nextNeuronIndex < len(nextLayer.Neurons); nextNeuronIndex++ {
				errorSum += nextLayer.Neurons[nextNeuronIndex].Weights[currentNeuronIndex] * nextError[nextNeuronIndex]
			}
			// Multiply by activation derivative
			derivative := 1.0
			if currentLayer.ActivationFuncName == "ReLU" {
				derivative = ReLUDerivative(currentLayer.LastOutputs[currentNeuronIndex])
			} else if currentLayer.ActivationFuncName == "Sigmoid" {
				derivative = SigmoidDerivative(currentLayer.LastOutputs[currentNeuronIndex])
			}
			currentErrors[currentNeuronIndex] = derivative * errorSum
		}
		layerErrors[l] = currentErrors
	}

	// UPDATE WEIGHTS (with optimizer support)
	for layerIndex := 0; layerIndex < len(net.Layers); layerIndex++ {
		layer := net.Layers[layerIndex]
		err := layerErrors[layerIndex]

		var layerInputs []float64
		if layerIndex == 0 {
			layerInputs = inputs
		} else {
			layerInputs = net.Layers[layerIndex-1].LastActivations
		}

		for neuronIndex := 0; neuronIndex < layer.NeuronNum; neuronIndex++ {
			eachNeuronInputLen := len(layerInputs)
			for weightIndex := 0; weightIndex < eachNeuronInputLen; weightIndex++ {
				gradient := err[neuronIndex] * layerInputs[weightIndex]

				if optimizer != nil {
					// Use optimizer
					key := GetKey(layerIndex, neuronIndex, weightIndex, false)
					layer.Neurons[neuronIndex].Weights[weightIndex] = optimizer.UpdateWeight(key, layer.Neurons[neuronIndex].Weights[weightIndex], gradient, learningRage)
				} else {
					// Standard gradient descent
					layer.Neurons[neuronIndex].Weights[weightIndex] -= learningRage * gradient
				}
			}

			// Update bias
			biasGradient := err[neuronIndex]
			if optimizer != nil {
				key := GetKey(layerIndex, neuronIndex, 0, true)
				layer.Neurons[neuronIndex].Bias = optimizer.UpdateWeight(key, layer.Neurons[neuronIndex].Bias, biasGradient, learningRage)
			} else {
				layer.Neurons[neuronIndex].Bias -= learningRage * biasGradient
			}
		}
	}
	return totalErr / float64(len(outputs))
}

// GetAccuracy calculates accuracy on a dataset
func (n *Network) GetAccuracy(dataset []TrainingData) float64 {
	if len(dataset) == 0 {
		return 0.0
	}

	correct := 0

	for _, data := range dataset {
		outputs := n.Forward(data.Inputs)

		// Find predicted class (highest output)
		predictedClass := 0
		maxOutput := outputs[0]
		for i := 1; i < len(outputs); i++ {
			if outputs[i] > maxOutput {
				maxOutput = outputs[i]
				predictedClass = i
			}
		}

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

// GetPredictedClass returns the predicted class for given inputs
func (n *Network) GetPredictedClass(inputs []float64) int {
	outputs := n.Forward(inputs)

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

// PrintNetworkInfo displays network structure and weights
func (n *Network) PrintNetworkInfo() {
	fmt.Printf("\n=== Network Architecture ===\n")
	fmt.Printf("Layers: %d (including output)\n", len(n.Layers))
	fmt.Printf("Architecture: %v\n", n.Architecture)

	for i, layer := range n.Layers {
		fmt.Printf("\nLayer %d (%s):\n", i, layer.ActivationFuncName)
		fmt.Printf("  Inputs: %d, Outputs: %d\n", len(layer.Neurons[0].Weights), layer.NeuronNum)
		fmt.Printf("  Parameters: %d weights + %d biases = %d total\n",
			layer.NeuronNum*len(layer.Neurons[0].Weights),
			layer.NeuronNum,
			layer.NeuronNum*len(layer.Neurons[0].Weights)+layer.NeuronNum)
	}

	// Calculate total parameters
	totalParams := 0
	for _, layer := range n.Layers {
		totalParams += layer.NeuronNum*len(layer.Neurons[0].Weights) + layer.NeuronNum
	}
	fmt.Printf("\nTotal Parameters: %d\n", totalParams)
	fmt.Printf("===========================\n\n")
}

func (n *Network) GetProbabilities(inputs []float64) []float64 {
	return n.Forward(inputs)
}
