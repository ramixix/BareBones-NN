package nn

import (
	"fmt"
	"math"
)

// Activation function & Activation Derivative function type
type ActivationFunction func(float64) float64

// type ActivationDerivative func(float64) float64

type ActivationType int

const (
	// None should be zero
	NoActivation ActivationType = iota
	ReLUActivation
	SigmoidActivation
	StepActivation
)

// StepFunction (Heaviside) - Classic Perceptron. Returns 1 if input >= 0, otherwise 0. Used for binary classification
func StepFunction(net float64) float64 {
	if net >= 0.0 {
		return 1.0
	}
	return 0.0
}

// Sigmoid (Logistic) - Smooth S-curve. Returns value between 0 and 1. Output can be interpreted as probability
// Formula: σ(z) = 1 / (1 + e^(-z))
// 1. Why Clip Sigmoid at ±20? e^(-1000) = number too small for computer so this might cause error or give 0. on the other hand sigmoid(20) = 0.9999999979... ≈ 1.0 = sigmoid(1000)
func Sigmoid(net float64) float64 {
	if net > 20 {
		return 1.0
	}
	if net < -20 {
		return 0.0
	}

	return 1.0 / (1.0 + math.Exp(-net))
}

// Formula: σ'(z) = σ(z) × (1 - σ(z))
// in reality the sigmoid derivative is : derivative := Sigmoid(z) * (1 - Sigmoid(z)). but this way we can sigmoid twice, instead we call it once and then call sigmoid derivative giving what sigmoid returned:
// output := Sigmoid(z)
// derivative := SigmoidDerivative(output)
func SigmoidDerivative(net float64) float64 {
	sig := Sigmoid(net)
	return sig * (1.0 - sig)
}

// ReLU (Rectified Linear Unit) - Most common in deep learning. Returns input if positive, 0 otherwise. Formula: ReLU(z) = max(0, z)
func ReLU(net float64) float64 {
	if net > 0 {
		return net
	}
	return 0.0
}

// Returns 1 if input > 0, otherwise 0
func ReLUDerivative(z float64) float64 {
	if z > 0 {
		return 1.0
	}
	return 0.0
}

// Formula: softmax(z_i) = e^(z_i) / sum(e^(z_j))
func Softmax(inputs []float64) []float64 {
	if len(inputs) == 0 {
		fmt.Println("[Warning] input empty")
		return inputs
	}

	// Find max for numerical stability
	// Prevents overflow with large numbers
	max := inputs[0]
	for _, v := range inputs {
		if v > max {
			max = v
		}
	}

	outputs := make([]float64, len(inputs)) // numerator here
	expSum := 0.0
	for i, in := range inputs {
		outputs[i] = math.Exp(in - max)
		expSum += outputs[i]
	}

	for i, _ := range outputs {
		outputs[i] /= expSum
	}
	return outputs

}

//	func getActivationName(activation ActivationFunction) string {
//		if activation == nil {
//			return "None"
//		}
//		// Compare function pointers
//		switch activation {
//		case ReLU:
//			return "ReLU"
//		case Sigmoid:
//			return "Sigmoid"
//		default:
//			return "Unknown"
//		}
//	}
func GetActivationFunction(activationType ActivationType) ActivationFunction {
	switch activationType {
	case ReLUActivation:
		return ReLU
	case SigmoidActivation:
		return Sigmoid
	case StepActivation:
		return StepFunction
	case NoActivation:
		return nil
	default:
		return nil
	}
}

func GetActivationName(activationType ActivationType) string {
	switch activationType {
	case ReLUActivation:
		return "ReLU"
	case SigmoidActivation:
		return "Sigmoid"
	case StepActivation:
		return "StepFunction (Heaviside)"
	case NoActivation:
		return "None"
	default:
		return "Unknown"
	}
}
