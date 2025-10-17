package main

import (
	"fmt"
	"neural-battelfield/nn"
	"syscall/js"
)

var classificationNeuron *nn.Neuron

type Soldeir struct {
	x       float64
	y       float64
	country string
}

// Global slice to store all soldiers
var soldiers []Soldeir

func initNeuron(this js.Value, args []js.Value) interface{} {
	classificationNeuron = nn.NewNeuron(2)
	fmt.Println("The Neural Network initialized!")
	fmt.Printf("intial wieghts : %.4f %.4f | Bias: %.4f\n", classificationNeuron.Weights[0], classificationNeuron.Weights[1], classificationNeuron.Bias)
	return nil
}

func testNeuronPrediction(this js.Value, args []js.Value) interface{} {
	if classificationNeuron == nil {
		fmt.Println("❌ Neuron not initialized yet!")
		return nil
	}
	x := args[0].Float()
	y := args[1].Float()

	input := []float64{x, y}
	output, net := classificationNeuron.Forward(input)

	fmt.Printf("📍 Testing point (%.0f, %.0f):\n", x, y)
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

	newSoldier := Soldeir{x: args[0].Float(), y: args[1].Float(), country: args[2].String()}

	soldiers = append(soldiers, newSoldier)
	fmt.Printf("[debug] Go received: %s soldier at (%.2f, %.2f) - Total: %d\n", args[2].String(), args[0].Float(), args[1].Float(), len(soldiers))

	return len(soldiers)
}

// removes all soldiers from the battlefield
func clearSoldiers(this js.Value, args []js.Value) interface{} {
	soldiers = []Soldeir{}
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
		if soldier.country == country {
			count++
		}
	}

	return count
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
	js.Global().Set("goTestNeuronPrediction", js.FuncOf(testNeuronPrediction))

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
