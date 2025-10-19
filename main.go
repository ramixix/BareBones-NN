package main

import (
	"fmt"
	"neural-battelfield/nn"
	"syscall/js"
)

// will set in getCanvasDimensions function by getting  the width and height from browser
var canvasWidth float64 = 1
var canvasHeight float64 = 1

func setCanvasDimensions(this js.Value, args []js.Value) interface{} {
	canvasWidth = args[0].Float()
	canvasHeight = args[1].Float()
	fmt.Printf("📐 Canvas dimensions set: %.0fx%.0f\n", canvasWidth, canvasHeight)
	return nil
}

var classificationNeuron *nn.Neuron
var soldiers []Soldeir
var trainingDataset []nn.TrainingData

type Soldeir struct {
	X       float64
	Y       float64
	Country string
}

func initNeuron(this js.Value, args []js.Value) interface{} {
	classificationNeuron = nn.NewNeuron(2)
	trainingDataset = []nn.TrainingData{} // Reset training data

	fmt.Println("The Neural Network initialized!")
	fmt.Printf("intial wieghts : %.4f %.4f | Bias: %.4f\n", classificationNeuron.Weights[0], classificationNeuron.Weights[1], classificationNeuron.Bias)
	return nil
}

func prepareTrainingData(this js.Value, args []js.Value) interface{} {
	trainingDataset = []nn.TrainingData{}

	usaCount := 0
	russiaCount := 0

	for _, soldier := range soldiers {
		var target float64

		if soldier.Country == "usa" {
			target = 1.0
			usaCount++
		} else if soldier.Country == "russia" {
			target = 0.0
			russiaCount++
		} else {
			continue // Skip other countries for now
		}

		normalizedX := soldier.X / canvasWidth
		normalizedY := soldier.Y / canvasHeight

		trainingDataset = append(trainingDataset, nn.TrainingData{
			Inputs: []float64{normalizedX, normalizedY},
			Target: target,
		})
		fmt.Printf("   %s: (%.0f, %.0f) → normalized (%.4f, %.4f) → target=%.0f\n",
			soldier.Country, soldier.X, soldier.Y, normalizedX, normalizedY, target)
	}

	fmt.Printf("📊 Training data prepared:\n")
	fmt.Printf("   🇺🇸 USA soldiers: %d\n", usaCount)
	fmt.Printf("   🇷🇺 Russia soldiers: %d\n", russiaCount)
	fmt.Printf("   Total examples: %d\n", len(trainingDataset))

	return len(trainingDataset)
}

func trainNeuron(this js.Value, args []js.Value) interface{} {
	if classificationNeuron == nil {
		fmt.Println("❌ Please initialize neuron first!")
		return nil
	}

	if len(trainingDataset) == 0 {
		fmt.Println("❌ No training data! Place USA and Russia soldiers first.")
		return nil
	}

	epochNum := args[0].Int()
	learningRate := args[1].Float()

	fmt.Printf("🎓 Starting training...\n")
	fmt.Printf("   Epochs: %d\n", epochNum)
	fmt.Printf("   Learning rate: %.3f\n", learningRate)
	fmt.Printf("   Training examples: %d\n", len(trainingDataset))

	accuracyHistory := classificationNeuron.TrainBatch(trainingDataset, epochNum, learningRate)

	finalAccuracy := accuracyHistory[len(accuracyHistory)-1]
	fmt.Printf("✅ Training complete!\n")
	fmt.Printf("   Final accuracy: %.1f%%\n", finalAccuracy*100)
	fmt.Printf("   New weights: [%.4f, %.4f]\n", classificationNeuron.Weights[0], classificationNeuron.Weights[1])
	fmt.Printf("   New bias: %.4f\n", classificationNeuron.Bias)

	jsArray := js.Global().Get("Array").New(len(accuracyHistory))
	for i, acc := range accuracyHistory {
		jsArray.SetIndex(i, acc*100)
	}
	return jsArray
}

func testNeuronPrediction(this js.Value, args []js.Value) interface{} {
	if classificationNeuron == nil {
		fmt.Println("❌ Neuron not initialized yet!")
		return nil
	}
	normalized_x := args[0].Float() / canvasWidth
	normalized_y := args[1].Float() / canvasWidth

	input := []float64{normalized_x, normalized_y}
	output, net := classificationNeuron.Forward(input)
	// output := classificationNeuron.Forward(input)

	fmt.Printf("📍 Testing point (%.0f, %.0f):\n", normalized_x, normalized_y)
	fmt.Printf("   z = %.4f\n", net)
	fmt.Printf("   Prediction: %.0f ", output)
	return output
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

	newSoldier := Soldeir{X: args[0].Float(), Y: args[1].Float(), Country: args[2].String()}

	soldiers = append(soldiers, newSoldier)
	fmt.Printf("[debug] Go received: %s soldier at (%.2f, %.2f) - Total: %d\n", args[2].String(), args[0].Float(), args[1].Float(), len(soldiers))

	return len(soldiers)
}

// removes all soldiers from the battlefield
func clearSoldiers(this js.Value, args []js.Value) interface{} {
	soldiers = []Soldeir{}
	trainingDataset = []nn.TrainingData{}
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

func getDecisionBoundary(this js.Value, args []js.Value) interface{} {
	if classificationNeuron == nil {
		return nil
	}

	width := args[0].Float()
	height := args[1].Float()

	w1 := classificationNeuron.Weights[0]
	w2 := classificationNeuron.Weights[1]
	b := classificationNeuron.Bias

	// Decision boundary: w1*x + w2*y + b = 0
	// Solve for y: y = -(w1/w2)*x - (b/w2)

	var x1, y1, x2, y2 float64

	if w2 == 0 {
		// Vertical line
		x1 = -b / w1
		y1 = 0
		x2 = x1
		y2 = height
	} else {
		// Normal line from left to right edge
		x1 = 0
		y1 = -(w1*x1 + b) / w2

		x2 = width
		y2 = -(w1*x2 + b) / w2
	}

	// Return as JavaScript object
	result := make(map[string]interface{})
	result["x1"] = x1
	result["y1"] = y1
	result["x2"] = x2
	result["y2"] = y2

	return result
}

func main() {
	// Create a channel to keep the program running
	// Without this, the program would exit immediately
	loop_channel := make(chan struct{})

	fmt.Println("[debug] Starting of main function in main.go")

	// Register our Go functions so JavaScript can call them
	// js.Global() gives us access to the JavaScript global scope (window)
	// We're adding our functions to 'window' object
	js.Global().Set("goAddSoldier", js.FuncOf(addSoldier))
	js.Global().Set("goClearSoldiers", js.FuncOf(clearSoldiers))
	js.Global().Set("goGetSoldierCount", js.FuncOf(getSoldierCount))
	js.Global().Set("goGetCountBySoldiersCountry", js.FuncOf(getCountBySoldiersCountry))

	js.Global().Set("goInitNeuron", js.FuncOf(initNeuron))
	js.Global().Set("goPrepareTrainingData", js.FuncOf(prepareTrainingData))
	js.Global().Set("goTrainNeuron", js.FuncOf(trainNeuron))
	js.Global().Set("goTestNeuronPrediction", js.FuncOf(testNeuronPrediction))
	js.Global().Set("goGetDecisionBoundary", js.FuncOf(getDecisionBoundary))

	js.Global().Set("goSetCanvasDimensions", js.FuncOf(setCanvasDimensions))

	fmt.Println("✅ Go functions registered and ready!")
	fmt.Println("📍 Available functions:")
	fmt.Println("   - goAddSoldier(x, y, country)")
	fmt.Println("   - goClearSoldiers()")
	fmt.Println("   - goGetSoldierCount()")
	fmt.Println("   - goGetCountBySoldiersCountry(country)")
	fmt.Println("   - goInitNeuron()")
	fmt.Println("   - goTestPrediction(x, y)")

	// Block forever so Go keeps running
	<-loop_channel
}
