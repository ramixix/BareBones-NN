package main

import (
	"barebones-nn/nn"
	"fmt"
	"syscall/js"
)

// will set in getCanvasDimensions function by getting  the width and height from browser
var (
	currentNeuron  *nn.Neuron
	currentLayer   *nn.Layer
	currentNetwork *nn.Network
	soldiers       []nn.Soldier
	dataset        []nn.TrainingData
	currentMode    nn.NetworkMode = nn.ModeSingleNeuron
	currentTask    nn.TaskType    = nn.TaskClassification
	optimizerType  nn.OptimizerType
	canvasWidth    float64 = 1
	canvasHeight   float64 = 1
)

func setMode(this js.Value, args []js.Value) interface{} {
	mode := args[0].Int()
	currentMode = nn.NetworkMode(mode)

	fmt.Printf("🔧 Mode changed to: %s\n", currentMode.String())
	fmt.Printf("   Max classes: %d\n", currentMode.MaxClasses())

	soldiers = []nn.Soldier{}
	dataset = []nn.TrainingData{}
	currentNeuron = nil
	currentLayer = nil
	currentNetwork = nil
	optimizerType = 0 // SGD, so no optimizer as default

	return nil
}

// setTask changes between classification and regression
func setTask(this js.Value, args []js.Value) interface{} {
	task := args[0].Int()
	currentTask = nn.TaskType(task)

	fmt.Printf("🎯 Task changed to: %s\n", currentTask.String())
	return nil
}

func getMaxClasses(this js.Value, args []js.Value) interface{} {
	return currentMode.MaxClasses()
}

func setCanvasDimensions(this js.Value, args []js.Value) interface{} {
	canvasWidth = args[0].Float()
	canvasHeight = args[1].Float()
	fmt.Printf("📐 Canvas dimensions set: %.0fx%.0f\n", canvasWidth, canvasHeight)
	return nil
}

func initNeuron(this js.Value, args []js.Value) interface{} {
	currentNeuron = nn.NewNeuron(2)
	fmt.Println("The Neural Network initialized!")
	currentNeuron.GetNeuronInfo()
	return nil
}

func initLayer(this js.Value, args []js.Value) interface{} {
	numClasses := args[0].Int()
	fmt.Printf("🧠 Initializing layer with %d neurons (multi-class)\n", numClasses)
	currentLayer = nn.NewLayer(numClasses, 2)
	currentLayer.PrintLayerInfo()
	return nil
}

func initNetwork(this js.Value, args []js.Value) interface{} {
	jsArchitecture := args[0]
	activationType := args[1].Int()
	taskType := currentTask

	architectureLength := jsArchitecture.Length()
	architecture := make([]int, architectureLength)
	for i := 0; i < architectureLength; i++ {
		architecture[i] = jsArchitecture.Index(i).Int()
	}

	fmt.Printf("🧠 Initializing Deep Network:\n")
	fmt.Printf("   Architecture: %v\n", architecture)
	fmt.Printf("   Hidden Activation: %s\n", nn.GetActivationName(nn.ActivationType(activationType)))
	fmt.Printf("   Task: %s\n", taskType.String())

	currentNetwork = nn.NewNetwork(architecture, nn.ActivationType(activationType), taskType)
	if currentNetwork != nil {
		currentNetwork.PrintNetworkInfo()
	}

	return nil
}

func testPrediction(this js.Value, args []js.Value) interface{} {
	if currentNeuron == nil {
		fmt.Println("❌ Neuron not initialized yet!")
		return nil
	}
	normalized_x := args[0].Float() / canvasWidth
	normalized_y := args[1].Float() / canvasWidth

	input := []float64{normalized_x, normalized_y}
	net := currentNeuron.Forward(input)
	prediction := net[0]

	binaryPrediction := 0.0
	if prediction >= 0.5 {
		binaryPrediction = 1.0
	}

	fmt.Printf("📍 Testing point (%.0f, %.0f):\n", normalized_x, normalized_y)
	fmt.Printf("   Prediction: %.0f ", prediction)
	fmt.Printf("   Binary: %.0f\n", binaryPrediction)
	return prediction
}

// Returns: interface{} means it can return any type (like 'any' in TypeScript)
func addSoldier(this js.Value, args []js.Value) interface{} {
	// Step 1: Extract data from JavaScript arguments
	// args[0] = x coordinate (JavaScript number)
	// args[1] = y coordinate (JavaScript number)
	// args[2] = country name (JavaScript string)
	if len(args) < 3 {
		fmt.Println("❌ Error: addSoldier needs 3 arguments")
		return nil
	}

	x := args[0].Float()
	y := args[1].Float()
	country := args[2].String()

	if !nn.IsValidCountry(country) {
		fmt.Printf("❌ Invalid country: %s\n", country)
		return nil
	}
	newSoldier := nn.Soldier{X: x, Y: y, Country: country}

	soldiers = append(soldiers, newSoldier)
	fmt.Printf("[debug] Go received: %s soldier at (%.2f, %.2f) - Total: %d\n", args[2].String(), args[0].Float(), args[1].Float(), len(soldiers))

	return len(soldiers)
}

// removes all soldiers from the battlefield
func clearSoldiers(this js.Value, args []js.Value) interface{} {
	soldiers = []nn.Soldier{}
	dataset = []nn.TrainingData{}
	fmt.Println("[debug] All soldiers cleared from Go backend")
	return nil
}

// returns how many soldiers are deployed
func getSoldierCount(this js.Value, args []js.Value) interface{} {
	return len(soldiers)
}

// returns count of soldiers for a specific country
func getCountBySoldiersCountry(this js.Value, args []js.Value) interface{} {
	country := args[0].String()

	count := 0
	for _, soldier := range soldiers {
		if soldier.Country == country {
			count++
		}
	}

	return count
}

func prepareTrainingData(this js.Value, args []js.Value) interface{} {
	if len(args) < 2 {
		fmt.Println("❌ Error: need 2 country names for binary classification")
		return 0
	}

	class0 := args[0].String()
	class1 := args[1].String()

	// Prepare binary dataset
	dataset = nn.PrepareDatasetBinary(soldiers, class0, class1, canvasWidth, canvasHeight)

	// Validate
	if err := nn.ValidateDataset(dataset); err != nil {
		fmt.Printf("❌ Dataset validation failed: %v\n", err)
		return 0
	}

	return len(dataset)
}

func trainNeuron(this js.Value, args []js.Value) interface{} {
	if currentNeuron == nil {
		fmt.Println("❌ Please initialize neuron first!")
		return nil
	}

	if len(dataset) == 0 {
		fmt.Println("❌ No training data! Place USA and Russia soldiers first.")
		return nil
	}

	epochNum := args[0].Int()
	learningRate := args[1].Float()
	if len(args) > 2 {
		optimizerType = nn.OptimizerType(args[2].Int())
	}

	optimizer := nn.InitializeOptimizer(optimizerType)
	config := nn.TrainingConfig{
		EpochNum:     epochNum,
		LearningRate: learningRate,
		Optimizer:    optimizer,
	}

	fmt.Printf("🎓 Starting training...\n")
	fmt.Printf("   Epochs: %d\n", epochNum)
	fmt.Printf("   Learning rate: %.3f\n", learningRate)
	fmt.Printf("   Training examples: %d\n", len(dataset))

	var trainingResult nn.TrainingResult = nn.TrainModel(currentNeuron, dataset, config)

	fmt.Printf("✅ Training complete!\n")
	fmt.Printf("   New weights: [%.4f, %.4f]\n", currentNeuron.Weights[0], currentNeuron.Weights[1])
	fmt.Printf("   New bias: %.4f\n", currentNeuron.Bias)

	result := make(map[string]interface{})
	jsAccuracy := js.Global().Get("Array").New(len(trainingResult.AccuracyHistory))
	for i, acc := range trainingResult.AccuracyHistory {
		jsAccuracy.SetIndex(i, acc*100)
	}

	jsLoss := js.Global().Get("Array").New(len(trainingResult.LossHistory))
	for i, loss := range trainingResult.LossHistory {
		jsLoss.SetIndex(i, loss)
	}
	result["accuracy"] = jsAccuracy
	result["loss"] = jsLoss

	return result
}

func getDecisionBoundary(this js.Value, args []js.Value) interface{} {
	if currentNeuron == nil {
		return nil
	}

	width := args[0].Float()
	height := args[1].Float()

	x1, y1, x2, y2 := currentNeuron.GetDecisionBoundary(width, height)

	// Return as JS object
	result := make(map[string]interface{})
	result["x1"] = x1
	result["y1"] = y1
	result["x2"] = x2
	result["y2"] = y2

	return result
}

func getNeuronWeights(this js.Value, args []js.Value) interface{} {
	if currentNeuron == nil {
		return nil
	}

	result := make(map[string]interface{})
	result["w1"] = currentNeuron.Weights[0]
	result["w2"] = currentNeuron.Weights[1]
	result["bias"] = currentNeuron.Bias
	// result["activation"] = currentNeuron.GetActivationName()

	return result
}

func prepareTrainingDataMultiClass(this js.Value, args []js.Value) interface{} {
	jsCountries := args[0]
	numCountries := jsCountries.Length()

	activeCountries := make([]string, numCountries)
	for i := range numCountries {
		activeCountries[i] = jsCountries.Index(i).String()
	}

	dataset = nn.PrepareDatasetMultiClass(soldiers, activeCountries, canvasWidth, canvasHeight)

	err := nn.ValidateDataset(dataset)
	if err != nil {
		fmt.Printf("❌ Dataset validation failed: %v\n", err)
		return 0
	}

	return len(dataset)
}

func trainLayer(this js.Value, args []js.Value) interface{} {
	if currentLayer == nil {
		fmt.Println("❌ No layer initialized!")
		return nil
	}

	if len(dataset) == 0 {
		fmt.Println("❌ No training data! Call prepareTrainingDataMultiClass first.")
		return nil
	}

	epochs := args[0].Int()
	learningRate := args[1].Float()
	if len(args) > 2 {
		optimizerType = nn.OptimizerType(args[2].Int())
	}

	optimizer := nn.InitializeOptimizer(optimizerType)
	config := nn.TrainingConfig{
		EpochNum:     epochs,
		LearningRate: learningRate,
		Optimizer:    optimizer,
	}

	var trainingResult nn.TrainingResult = nn.TrainModel(currentLayer, dataset, config)

	result := make(map[string]interface{})

	jsAccuracy := js.Global().Get("Array").New(len(trainingResult.AccuracyHistory))
	for i, acc := range trainingResult.AccuracyHistory {
		jsAccuracy.SetIndex(i, acc*100)
	}

	jsLoss := js.Global().Get("Array").New(len(trainingResult.LossHistory))
	for i, loss := range trainingResult.LossHistory {
		jsLoss.SetIndex(i, loss)
	}

	result["accuracy"] = jsAccuracy
	result["loss"] = jsLoss

	return result
}

func getLayerProbabilities(this js.Value, args []js.Value) interface{} {
	if currentLayer == nil {
		return nil
	}

	x := args[0].Float()
	y := args[1].Float()

	// Normalize
	normalizedX := x / canvasWidth
	normalizedY := y / canvasHeight
	inputs := []float64{normalizedX, normalizedY}

	// Get probabilities
	probabilities := currentLayer.Forward(inputs)

	// Convert to JS array
	jsArray := js.Global().Get("Array").New(len(probabilities))
	for i, prob := range probabilities {
		jsArray.SetIndex(i, prob)
	}

	return jsArray
}

// ======================================================================================
//
//	Train Network + (Test Prediction Function + Get Network probablities) Test
//
// ======================================================================================

// prepareTrainingDataNetwork prepares data based on task type
func prepareTrainingDataNetwork(this js.Value, args []js.Value) interface{} {
	if currentTask == nn.TaskClassification {
		// Multi-class classification
		jsCountries := args[0]
		numCountries := jsCountries.Length()

		activeCountries := make([]string, numCountries)
		for i := 0; i < numCountries; i++ {
			activeCountries[i] = jsCountries.Index(i).String()
		}

		dataset = nn.PrepareDatasetMultiClass(soldiers, activeCountries, canvasWidth, canvasHeight)

	} else {
		// Regression
		dataset = nn.PrepareDatasetRegression(soldiers, canvasWidth, canvasHeight)
	}

	if err := nn.ValidateDataset(dataset); err != nil {
		fmt.Printf("❌ Dataset validation failed: %v\n", err)
		return 0
	}

	return len(dataset)
}

// trainNetwork trains the deep network (Phase 3)
func trainNetwork(this js.Value, args []js.Value) interface{} {
	if currentNetwork == nil {
		fmt.Println("❌ No network initialized!")
		return nil
	}

	if len(dataset) == 0 {
		fmt.Println("❌ No training data! Call prepareTrainingDataMultiClass first.")
		return nil
	}

	epochs := args[0].Int()
	learningRate := args[1].Float()
	if len(args) > 2 {
		optimizerType = nn.OptimizerType(args[2].Int())
	}

	optimizer := nn.InitializeOptimizer(optimizerType)
	config := nn.TrainingConfig{
		EpochNum:     epochs,
		LearningRate: learningRate,
		Optimizer:    optimizer,
	}

	// fmt.Printf("🎓 Training Deep Network:\n")

	fmt.Printf("\n🎓 Training %s Network:\n", currentTask.String())
	fmt.Printf("   Architecture: %v\n", currentNetwork.Architecture)
	fmt.Printf("   Epochs: %d\n", epochs)
	fmt.Printf("   Learning Rate: %.4f\n", learningRate)

	// Train using generic training function
	var trainingResult nn.TrainingResult = nn.TrainModel(currentNetwork, dataset, config)

	// For regression, also report MSE
	if currentTask == nn.TaskRegression {
		mse := currentNetwork.GetMSE(dataset)
		rmse := currentNetwork.GetRMSE(dataset)
		fmt.Printf("   Final MSE: %.6f\n", mse)
		fmt.Printf("   Final RMSE: %.6f\n", rmse)
	}

	// Convert to JS array
	result := make(map[string]interface{})
	jsAccuracy := js.Global().Get("Array").New(len(trainingResult.AccuracyHistory))
	for i, val := range trainingResult.AccuracyHistory {
		if currentTask == nn.TaskClassification {
			jsAccuracy.SetIndex(i, val*100)
		} else {
			jsAccuracy.SetIndex(i, val)
		}
	}

	jsLoss := js.Global().Get("Array").New(len(trainingResult.LossHistory))
	for i, loss := range trainingResult.LossHistory {
		jsLoss.SetIndex(i, loss)
	}

	result["accuracy"] = jsAccuracy
	result["loss"] = jsLoss

	return result
}

// testPredictionNetwork tests network prediction at a point (Phase 3)
func testPredictionNetwork(this js.Value, args []js.Value) interface{} {
	if currentNetwork == nil {
		fmt.Println("❌ No network initialized!")
		return nil
	}

	x := args[0].Float()
	y := args[1].Float()

	// Normalize
	normalizedX := x / canvasWidth
	normalizedY := y / canvasHeight
	inputs := []float64{normalizedX, normalizedY}

	// Predict
	probabilities := currentNetwork.Forward(inputs)
	predictedClass := currentNetwork.GetPredictedClass(inputs)

	fmt.Printf("📍 Deep Network prediction for (%.0f, %.0f):\n", x, y)
	fmt.Printf("   Normalized: (%.4f, %.4f)\n", normalizedX, normalizedY)
	fmt.Printf("   Probabilities:\n")

	for i, prob := range probabilities {
		country := nn.GetCountryByIndex(i)
		if country != "" {
			fmt.Printf("      %s: %.4f (%.1f%%)\n", country, prob, prob*100)
		}
	}

	predictedCountry := nn.GetCountryByIndex(predictedClass)
	fmt.Printf("   Predicted: %s (class %d)\n", predictedCountry, predictedClass)

	return predictedClass
}

// getNetworkProbabilities returns probabilities for a given point (Phase 3)
func getNetworkProbabilities(this js.Value, args []js.Value) interface{} {
	if currentNetwork == nil {
		return nil
	}

	x := args[0].Float()
	y := args[1].Float()

	// Normalize
	normalizedX := x / canvasWidth
	normalizedY := y / canvasHeight

	// default inputs consider for classification
	inputs := []float64{normalizedX, normalizedY}
	// buf if task is regression then input will be modified
	if currentTask == nn.TaskRegression {
		inputs = []float64{normalizedX}
	}

	// Get probabilities
	probabilities := currentNetwork.Forward(inputs)

	// Convert to JS array
	jsArray := js.Global().Get("Array").New(len(probabilities))
	for i, prob := range probabilities {
		jsArray.SetIndex(i, prob)
	}

	if currentTask == nn.TaskRegression {
		return probabilities[0]
	}

	return jsArray
}

func main() {
	done := make(chan struct{})

	fmt.Println("🚀 Neural Battlefield Go Backend Starting...")

	// Mode management
	js.Global().Set("goSetMode", js.FuncOf(setMode))
	js.Global().Set("goGetMaxClasses", js.FuncOf(getMaxClasses))

	// Neuron initialization
	js.Global().Set("goInitNeuron", js.FuncOf(initNeuron))
	// js.Global().Set("goSetActivation", js.FuncOf(setActivation))

	// Layer initialization
	js.Global().Set("goInitLayer", js.FuncOf(initLayer))
	js.Global().Set("goGetLayerProbabilities", js.FuncOf(getLayerProbabilities))

	// Network initialization
	js.Global().Set("goInitNetwork", js.FuncOf(initNetwork))
	js.Global().Set("goPrepareTrainingDataNetwork", js.FuncOf(prepareTrainingDataNetwork))

	// Soldier management
	js.Global().Set("goAddSoldier", js.FuncOf(addSoldier))
	js.Global().Set("goClearSoldiers", js.FuncOf(clearSoldiers))
	js.Global().Set("goGetSoldierCount", js.FuncOf(getSoldierCount))
	js.Global().Set("goGetSoldiersByCountry", js.FuncOf(getCountBySoldiersCountry))

	// Canvas
	js.Global().Set("goSetCanvasDimensions", js.FuncOf(setCanvasDimensions))

	// Training (Singole-Layer Single-Nueron)
	js.Global().Set("goPrepareTrainingData", js.FuncOf(prepareTrainingData))
	js.Global().Set("goTrainNeuron", js.FuncOf(trainNeuron))

	// Traningin (Single-Layer Multi-Neuron)
	js.Global().Set("goPrepareTrainingDataMultiClass", js.FuncOf(prepareTrainingDataMultiClass))
	js.Global().Set("goTrainLayer", js.FuncOf(trainLayer))

	// Traningin (Multi-Layer Multi-Neuron)
	js.Global().Set("goTrainNetwork", js.FuncOf(trainNetwork))

	// Prediction & Visualization
	js.Global().Set("goTestPrediction", js.FuncOf(testPrediction))
	js.Global().Set("goGetDecisionBoundary", js.FuncOf(getDecisionBoundary))
	js.Global().Set("goGetNeuronWeights", js.FuncOf(getNeuronWeights))

	// Prediction & Visualization (Phase 3) ← ADD THIS SECTION
	js.Global().Set("goTestPredictionNetwork", js.FuncOf(testPredictionNetwork))
	js.Global().Set("goGetNetworkProbabilities", js.FuncOf(getNetworkProbabilities))

	// Task selection
	js.Global().Set("goSetTask", js.FuncOf(setTask))

	fmt.Println("\n✅ All functions registered!")
	fmt.Println("\n📍 Phase 1 (Single Neuron - Binary):")
	fmt.Println("   goInitNeuron(useStep), goTrainNeuron(epochs, lr)")
	fmt.Println("\n📍 Phase 2 (Single Layer - Multi-Class):")
	fmt.Println("   goInitLayer(numClasses), goTrainLayer(epochs, lr)")
	fmt.Println("\n📍 Phase 3 (Deep Network - Non-Linear):")
	fmt.Println("   goInitNetwork(architecture, activation), goTrainNetwork(epochs, lr)")
	fmt.Println("\n🎮 Ready for all 3 phases!\n")

	<-done
}
