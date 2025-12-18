package nn

import (
	"fmt"
	"math"
)

type OptimizerType int

const (
	OptimizerNone OptimizerType = iota
	OptimizerMomentum
	OptimizerAdam
)

type Optimizer interface {
	GetOptimizerName() string
	UpdateWeight(key string, currentWeight float64, gradient float64, learningRate float64) float64
	ResetOptimizer()
}

type MomentumOptimizer struct {
	Velocity map[string]float64
	Momentum float64 // (typically 0.9)
}

type AdamOptimizer struct {
	// For Adam: first moment (m) and second moment (v) estimates
	M map[string]float64
	V map[string]float64
	//timestep counter
	Timestep map[string]int
	// Constants use in adam Optimization
	Beta1   float64 //(typically 0.9)
	Beta2   float64 // (typically 0.999)
	Epsilon float64 // (typically 1e-8)
}

func GetKey(layerIdx, neuronIdx, weightIdx int, isBias bool) string {
	if isBias {
		return fmt.Sprintf("l%d_n%d_bias", layerIdx, neuronIdx)
	}
	return fmt.Sprintf("l%d_n%d_w%d", layerIdx, neuronIdx, weightIdx)
}

func (m *MomentumOptimizer) GetOptimizerName() string {
	return fmt.Sprintf("Momentum (%.2f)", m.Momentum)
}

func (a *AdamOptimizer) GetOptimizerName() string {
	return fmt.Sprintf("Adam (β1=%.2f, β2=%.3f)", a.Beta1, a.Beta2)
}

func InitializeOptimizer(optimType OptimizerType) Optimizer {
	if optimType == OptimizerMomentum {
		return &MomentumOptimizer{
			Velocity: make(map[string]float64),
			Momentum: 0.9,
		}
	}

	if optimType == OptimizerAdam {
		return &AdamOptimizer{
			M:        make(map[string]float64),
			V:        make(map[string]float64),
			Timestep: make(map[string]int),
			Beta1:    0.9,
			Beta2:    0.999,
			Epsilon:  1e-8,
		}
	}
	return nil
}

func (m *MomentumOptimizer) UpdateWeight(key string, currentWeight float64, gradient float64, learningRate float64) float64 {
	if _, exists := m.Velocity[key]; !exists {
		m.Velocity[key] = 0.0
	}

	// Update velocity: v = momentum * v - learningRate * gradient
	m.Velocity[key] = m.Momentum*m.Velocity[key] - learningRate*gradient

	// Update weight: w = w + v
	return currentWeight + m.Velocity[key]
}

func (a *AdamOptimizer) UpdateWeight(key string, currentWeight float64, gradient float64, learningRate float64) float64 {
	// Initialize m and v if needed
	if _, exists := a.M[key]; !exists {
		a.M[key] = 0.0
		a.V[key] = 0.0
		a.Timestep[key] = 0
	}

	a.Timestep[key]++

	// Pre-calculate constants for readability and minor optimization
	beta1Comp := 1.0 - a.Beta1
	beta2Comp := 1.0 - a.Beta2
	t := float64(a.Timestep[key])

	// Update biased first moment estimate (M)
	a.M[key] = a.Beta1*a.M[key] + beta1Comp*gradient

	// Update biased second raw moment estimate (V)
	a.V[key] = a.Beta2*a.V[key] + beta2Comp*gradient*gradient

	// Compute bias-corrected first moment estimate (M-hat)
	mHat := a.M[key] / (1 - math.Pow(a.Beta1, t))

	// Compute bias-corrected second raw moment estimate (V-hat)
	vHat := a.V[key] / (1 - math.Pow(a.Beta2, t))

	// Update weight: w = w - lr * mHat / (sqrt(vHat) + epsilon)
	return currentWeight - learningRate*mHat/(math.Sqrt(vHat)+a.Epsilon)
}

func (m *MomentumOptimizer) ResetOptimizer() {
	m.Velocity = make(map[string]float64)
}

func (a *AdamOptimizer) ResetOptimizer() {
	a.M = make(map[string]float64)
	a.V = make(map[string]float64)
	a.Timestep = make(map[string]int)
}
