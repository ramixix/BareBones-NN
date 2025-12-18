package nn

import (
	"fmt"
	"math/rand"
)

// TrainingResult contains both accuracy and loss history
type TrainingResult struct {
	AccuracyHistory []float64
	LossHistory     []float64
}

func TrainModel(model Trainable, dataset []TrainingData, config TrainingConfig) TrainingResult {
	optimizer := config.Optimizer
	if optimizer != nil {
		optimizer.ResetOptimizer()
	}
	fmt.Println("After")

	// Store accuracy after each epoch (for plotting learning curve)
	accuracyHistory := make([]float64, config.EpochNum)
	lossHistory := make([]float64, config.EpochNum)

	fmt.Printf("\n🎓 Starting Training:\n")
	fmt.Printf("   Epochs: %d\n", config.EpochNum)
	fmt.Printf("   Learning Rate: %.4f\n", config.LearningRate)

	// Print optimizer info
	optimizerName := "None"
	if optimizer != nil {
		optimizerName = optimizer.GetOptimizerName()
	}
	fmt.Printf("   Optimizer: %s\n", optimizerName)
	fmt.Printf("   Training Examples: %d\n", len(dataset))

	initialAcc := model.GetAccuracy(dataset)
	fmt.Printf("   Initial Accuracy: %.1f%%\n\n", initialAcc*100)

	// Train for specified number of epochs
	for epoch := 0; epoch < config.EpochNum; epoch++ {
		fmt.Printf("Epoch number : %d\t", epoch)

		totalError := 0.0
		for _, data := range dataset {
			err := model.Train(data.Inputs, data.Targets, config.LearningRate, optimizer)
			totalError += err
		}

		// Calculate accuracy for this epoch
		// accuracy = correct / total
		accuracyHistory[epoch] = model.GetAccuracy(dataset)
		lossHistory[epoch] = totalError / float64(len(dataset))

		if epoch%50 == 0 || epoch == config.EpochNum-1 {
			fmt.Printf("   Epoch %d: Accuracy=%.1f%%, AvgError=%.4f\n",
				epoch, accuracyHistory[epoch]*100, lossHistory[epoch])
		}

	}

	finalAcc := accuracyHistory[config.EpochNum-1]
	finalLoss := lossHistory[config.EpochNum-1]
	fmt.Printf("\n✅ Training Complete! Final Accuracy: %.1f%%, Final Loss: %.4f\n\n", finalAcc*100, finalLoss)

	return TrainingResult{
		AccuracyHistory: accuracyHistory,
		LossHistory:     lossHistory,
	}
}

func PrepareDatasetBinary(soldiers []Soldier, class0Name, class1Name string, canvasWidth, canvasHeight float64) []TrainingData {
	dataset := []TrainingData{}

	fmt.Printf("📊 Preparing Binary Classification Dataset:\n")
	fmt.Printf("   Class 0 (target=1): %s\n", class0Name)
	fmt.Printf("   Class 1 (target=0): %s\n", class1Name)
	fmt.Printf("   Canvas: %.0fx%.0f\n\n", canvasWidth, canvasHeight)

	class0Count := 0
	class1Count := 0

	for _, soldier := range soldiers {
		var target float64

		if soldier.Country == class0Name {
			target = 1.0
			class0Count++
		} else if soldier.Country == class1Name {
			target = 0.0
			class1Count++
		} else {
			// Skip soldiers from other countries
			continue
		}

		// Normalize coordinates to [0, 1]
		normalizedX := soldier.X / canvasWidth
		normalizedY := soldier.Y / canvasHeight

		dataset = append(dataset, TrainingData{
			Inputs:  []float64{normalizedX, normalizedY},
			Targets: []float64{target},
			Label:   soldier.Country,
		})
	}

	fmt.Printf("✅ Dataset prepared:\n")
	fmt.Printf("   %s: %d soldiers\n", class0Name, class0Count)
	fmt.Printf("   %s: %d soldiers\n", class1Name, class1Count)
	fmt.Printf("   Total: %d examples\n\n", len(dataset))

	return dataset
}

// PrepareDatasetRegression converts soldiers to regression dataset. (predicting y-coordinate from x-coordinate)
func PrepareDatasetRegression(soldiers []Soldier, canvasWidth, canvasHeight float64) []TrainingData {
	dataset := []TrainingData{}

	fmt.Printf("📊 Preparing Regression Dataset:\n")
	fmt.Printf("   Task: Predict Y from X coordinate\n")
	fmt.Printf("   Canvas: %.0fx%.0f\n\n", canvasWidth, canvasHeight)

	for _, soldier := range soldiers {
		// Normalize coordinates
		normalizedX := soldier.X / canvasWidth
		normalizedY := soldier.Y / canvasHeight

		// For regression: Input = [x], Target = [y]
		// (Predict y-coordinate from x-coordinate)
		dataset = append(dataset, TrainingData{
			Inputs:  []float64{normalizedX},
			Targets: []float64{normalizedY},
			Label:   soldier.Country,
		})
	}

	fmt.Printf("✅ Prepared %d regression examples\n\n", len(dataset))
	return dataset
}

func PrepareDatasetMultiClass(soldiers []Soldier, activeCountries []string, canvasWidth, canvasHeight float64) []TrainingData {
	dataset := []TrainingData{}

	fmt.Printf("📊 Preparing Multi-Class Dataset:\n")
	fmt.Printf("   Active countries: %v\n", activeCountries)
	fmt.Printf("   Canvas: %.0fx%.0f\n\n", canvasWidth, canvasHeight)

	numCountries := len(activeCountries)
	countryToIndex := make(map[string]int)
	for index, country := range activeCountries {
		countryToIndex[country] = index
	}

	countMap := make(map[string]int)
	for _, soldier := range soldiers {
		countryIndex, exists := countryToIndex[soldier.Country]
		if !exists {
			// Skip soldiers from non-active countries
			continue
		}
		targets := make([]float64, numCountries)
		targets[countryIndex] = 1.0

		normalized_x := soldier.X / canvasWidth
		normalized_y := soldier.Y / canvasHeight
		inputs := []float64{normalized_x, normalized_y}

		dataset = append(dataset, TrainingData{
			Inputs:  inputs,
			Targets: targets,
			Label:   soldier.Country,
		})
		countMap[soldier.Country] += 1

	}
	fmt.Printf("✅ Dataset prepared:\n")
	for _, country := range activeCountries {
		if count, exists := countMap[country]; exists {
			fmt.Printf("   %s: %d soldiers\n", country, count)
		}
	}
	fmt.Printf("   Total: %d examples\n\n", len(dataset))

	return dataset
}

// ValidateDataset checks if dataset is valid for training
func ValidateDataset(dataset []TrainingData) error {
	if len(dataset) == 0 {
		return fmt.Errorf("dataset is empty")
	}

	// Check all examples have same input size
	inputSize := len(dataset[0].Inputs)
	for i, data := range dataset {
		if len(data.Inputs) != inputSize {
			return fmt.Errorf("example %d has %d inputs, expected %d",
				i, len(data.Inputs), inputSize)
		}
	}

	// Check all examples have same target size
	targetSize := len(dataset[0].Targets)
	for i, data := range dataset {
		if len(data.Targets) != targetSize {
			return fmt.Errorf("example %d has %d targets, expected %d",
				i, len(data.Targets), targetSize)
		}
	}

	return nil
}

// GetClassBalance returns count of each class in binary dataset
func GetClassBalance(dataset []TrainingData) (class0Count, class1Count int) {
	for _, data := range dataset {
		if data.Targets[0] == 1.0 {
			class0Count++
		} else {
			class1Count++
		}
	}
	return
}

// ShuffleDataset randomly shuffles the dataset (for better training)
// Not critical for Phase 1, but good practice
func ShuffleDataset(dataset []TrainingData) []TrainingData {
	shuffled := make([]TrainingData, len(dataset))
	copy(shuffled, dataset)

	// Fisher-Yates shuffle
	for i := len(shuffled) - 1; i > 0; i-- {
		j := rand.Intn(i + 1)
		shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
	}

	return shuffled
}
