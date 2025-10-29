package main

import (
	"fmt"
	"neural-battelfield/nn"
	"syscall/js"
)

// will set in getCanvasDimensions function by getting  the width and height from browser
var (
	currentNeuron *nn.Neuron
	currentLayer  *nn.Layer
	soldiers      []nn.Soldier
	dataset       []nn.TrainingData
	currentMode   nn.NetworkMode = nn.ModeSingleNeuron
	canvasWidth   float64        = 1
	canvasHeight  float64        = 1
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

	config := nn.TrainingConfig{EpochNum: epochNum, LearningRate: learningRate}

	fmt.Printf("🎓 Starting training...\n")
	fmt.Printf("   Epochs: %d\n", epochNum)
	fmt.Printf("   Learning rate: %.3f\n", learningRate)
	fmt.Printf("   Training examples: %d\n", len(dataset))

	accuracyHistory := nn.TrainBatch(currentNeuron, dataset, config)

	fmt.Printf("✅ Training complete!\n")
	fmt.Printf("   New weights: [%.4f, %.4f]\n", currentNeuron.Weights[0], currentNeuron.Weights[1])
	fmt.Printf("   New bias: %.4f\n", currentNeuron.Bias)

	jsArray := js.Global().Get("Array").New(len(accuracyHistory))
	for i, acc := range accuracyHistory {
		jsArray.SetIndex(i, acc*100)
	}
	return jsArray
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

	fmt.Printf("📊 Preparing Multi-Class Dataset:\n")
	fmt.Printf("   Active countries: %v\n", activeCountries)

	countryToIndex := make(map[string]int)
	for index, country := range activeCountries {
		countryToIndex[country] = index
	}

	dataset = []nn.TrainingData{}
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

		dataset = append(dataset, nn.TrainingData{
			Inputs:  inputs,
			Targets: targets,
			Label:   soldier.Country,
		})
		countMap[soldier.Country] += 1

	}
	err := nn.ValidateDataset(dataset)
	if err != nil {
		fmt.Printf("❌ Dataset validation failed: %v\n", err)
		return 0
	}
	fmt.Printf("✅ Dataset prepared:\n")

	for _, country := range activeCountries {
		if count, exists := countMap[country]; exists {
			fmt.Printf("   %s: %d soldiers\n", country, count)
		}
	}
	fmt.Printf("   Total: %d examples\n\n", len(dataset))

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

	config := nn.TrainingConfig{EpochNum: epochs, LearningRate: learningRate}

	accuracyHistory := nn.TrainBatch(currentLayer, dataset, config)

	jsArray := js.Global().Get("Array").New(len(accuracyHistory))
	for i, acc := range accuracyHistory {
		jsArray.SetIndex(i, acc*100)
	}
	return jsArray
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

func main() {
	done := make(chan struct{})

	fmt.Println("🚀 Neural Battlefield Go Backend Starting...")
	fmt.Println("📦 Organized Architecture - Phase 1: Single Neuron")

	// Mode management
	js.Global().Set("goSetMode", js.FuncOf(setMode))
	js.Global().Set("goGetMaxClasses", js.FuncOf(getMaxClasses))

	// Neuron initialization
	js.Global().Set("goInitNeuron", js.FuncOf(initNeuron))
	// js.Global().Set("goSetActivation", js.FuncOf(setActivation))

	// Layer initialization
	js.Global().Set("goInitLayer", js.FuncOf(initLayer))
	js.Global().Set("goPrepareTrainingDataMultiClass", js.FuncOf(prepareTrainingDataMultiClass))
	js.Global().Set("goTrainLayer", js.FuncOf(trainLayer))
	js.Global().Set("goGetLayerProbabilities", js.FuncOf(getLayerProbabilities))

	// Soldier management
	js.Global().Set("goAddSoldier", js.FuncOf(addSoldier))
	js.Global().Set("goClearSoldiers", js.FuncOf(clearSoldiers))
	js.Global().Set("goGetSoldierCount", js.FuncOf(getSoldierCount))
	js.Global().Set("goGetSoldiersByCountry", js.FuncOf(getCountBySoldiersCountry))

	// Canvas
	js.Global().Set("goSetCanvasDimensions", js.FuncOf(setCanvasDimensions))

	// Training (Phase 1)
	js.Global().Set("goPrepareTrainingData", js.FuncOf(prepareTrainingData))
	js.Global().Set("goTrainNeuron", js.FuncOf(trainNeuron))

	// Prediction & Visualization
	js.Global().Set("goTestPrediction", js.FuncOf(testPrediction))
	js.Global().Set("goGetDecisionBoundary", js.FuncOf(getDecisionBoundary))
	js.Global().Set("goGetNeuronWeights", js.FuncOf(getNeuronWeights))

	fmt.Println("\n✅ All functions registered!")
	fmt.Println("\n📍 Available Functions:")
	fmt.Println("   Mode: goSetMode(mode), goGetMaxClasses()")
	fmt.Println("   Init: goInitNeuron(useStep), goSetActivation(useStep)")
	fmt.Println("   Soldiers: goAddSoldier(x,y,country), goClearSoldiers()")
	fmt.Println("   Training: goPrepareTrainingData(class0,class1), goTrainNeuron(epochs,lr)")
	fmt.Println("   Visualization: goGetDecisionBoundary(w,h), goGetNeuronWeights()")
	fmt.Println("\n🎮 Ready for Phase 1: Single Neuron Binary Classification!\n")

	<-done
}
