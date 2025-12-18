package nn

type Soldier struct {
	X       float64
	Y       float64
	Country string
}

// Trainable interface - any neural network component that can learn. This allows us to write generic training code that works for:
// - Single neuron
// - Single layer
// - Multi-layer network
type Trainable interface {
	// Forward pass: given inputs, return predictions
	Forward(inputs []float64) []float64
	// Train on one example: update weights based on error. Returns error value for monitoring
	Train(inputs []float64, targets []float64, learningRate float64, optimizer Optimizer) float64
	// Calculate accuracy on a dataset
	GetAccuracy(dataset []TrainingData) float64
}

type TrainingData struct {
	Inputs  []float64 // [x, y] normalized coordinates
	Targets []float64 // For single neuron: [1] or [0], For multi-class: [1,0,0,0,0,0] (one-hot)
	Label   string    // "USA", "RUSSIA", "CHINA", etc.
}

type TrainingConfig struct {
	EpochNum     int
	LearningRate float64
	Optimizer    Optimizer
}

// ==========================================================================
// ==========================================================================

type NetworkMode int

const (
	ModeSingleNeuron NetworkMode = iota //perceptron
	ModeSingleLayer                     // multi-neuron, single layer
	ModeMultiLayer                      // deep netwrok , multi-neuron multi-layer
)

func (m NetworkMode) String() string {
	switch m {
	case ModeSingleNeuron:
		return "Single Neuron"
	case ModeSingleLayer:
		return "Single Layer Multi-Neron/Class"
	case ModeMultiLayer:
		return "Deep Network (Multi-Layer Multi-Neuron)"
	default:
		return "Unknown"
	}
}

func (m NetworkMode) MaxClasses() int {
	switch m {
	case ModeSingleNeuron:
		return 2
	case ModeSingleLayer, ModeMultiLayer:
		return 6
	default:
		return 2
	}
}

// ==========================================================================
// ==========================================================================

// TaskType represents the type of learning task
type TaskType int

const (
	TaskClassification TaskType = iota // Predict categories
	TaskRegression                     // Predict continuous values
)

func (t TaskType) String() string {
	switch t {
	case TaskClassification:
		return "Classification"
	case TaskRegression:
		return "Regression"
	default:
		return "Unknown"
	}
}

// ==========================================================================
// ==========================================================================

var ValidCountries = []string{
	"usa",
	"russia",
	"china",
	"uk",
	"france",
	"germany",
}

// IsValidCountry checks if a country name is valid
func IsValidCountry(country string) bool {
	for _, valid := range ValidCountries {
		if valid == country {
			return true
		}
	}
	return false
}

// GetCountryIndex returns the index of a country (for one-hot encoding)
// Returns -1 if not found
func GetCountryIndex(country string) int {
	for i, valid := range ValidCountries {
		if valid == country {
			return i
		}
	}
	return -1
}

// GetCountryByIndex returns country name from index
// Returns empty string if invalid
func GetCountryByIndex(index int) string {
	if index >= 0 && index < len(ValidCountries) {
		return ValidCountries[index]
	}
	return ""
}
