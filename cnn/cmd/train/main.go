// cmd/train/main.go
package main

import (
	"fmt"
	"log"
	"time"

	"barebones-nn/cnn"
	"barebones-nn/cnn/data"
)

func main() {
	fmt.Println("=== MNIST CNN Training ===")
	fmt.Println()

	// Load MNIST data
	// Download from: http://yann.lecun.com/exdb/mnist/
	// Files needed:
	// - train-images-idx3-ubyte.gz
	// - train-labels-idx1-ubyte.gz
	// - t10k-images-idx3-ubyte.gz
	// - t10k-labels-idx1-ubyte.gz

	fmt.Println("Loading training data...")
	trainImages, trainLabels, err := data.LoadMNIST("data/train-images-idx3-ubyte.gz", "data/train-labels-idx1-ubyte.gz")
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println("Loading test data...")
	testImages, testLabels, err := data.LoadMNIST("data/t10k-images-idx3-ubyte.gz", "data/t10k-labels-idx1-ubyte.gz")
	if err != nil {
		log.Fatal(err)
	}

	// Use subset for faster training (remove this for full training)
	trainImages = trainImages[:]
	trainLabels = trainLabels[:]
	testImages = testImages[:1000]
	testLabels = testLabels[:1000]

	fmt.Printf("Training set: %d images\n", len(trainImages))
	fmt.Printf("Test set: %d images\n", len(testImages))
	fmt.Println()

	// Create network
	fmt.Println("Initializing CNN...")
	cnnNetwork := cnn.NewCNNNetwork()
	fmt.Println("Architecture:")
	fmt.Println("  Input: 28x28x1")
	fmt.Println("  Conv1: 3x3x8 -> 26x26x8")
	fmt.Println("  Pool1: 2x2 -> 13x13x8")
	fmt.Println("  Conv2: 3x3x16 -> 11x11x16")
	fmt.Println("  Pool2: 2x2 -> 5x5x16")
	fmt.Println("  FC1: 400 -> 128")
	fmt.Println("  FC2: 128 -> 10")
	fmt.Println()

	// Training parameters
	epochs := 5
	learningRate := 0.01
	batchSize := 1 // Simple SGD for now

	fmt.Println("Training parameters:")
	fmt.Printf("  Epochs: %d\n", epochs)
	fmt.Printf("  Learning rate: %.4f\n", learningRate)
	fmt.Printf("  Batch size: %d\n", batchSize)
	fmt.Println()

	// Train
	startTime := time.Now()
	cnnNetwork.Train(trainImages, trainLabels, epochs, learningRate, nil)
	duration := time.Since(startTime)

	fmt.Println()
	fmt.Printf("Training completed in %v\n", duration)
	fmt.Println()

	// Test
	fmt.Println("Evaluating on test set...")
	correct := 0
	for i := 0; i < len(testImages); i++ {
		predicted := cnnNetwork.Predict(testImages[i])
		if predicted == testLabels[i] {
			correct++
		}
	}
	testAccuracy := float64(correct) / float64(len(testImages)) * 100
	fmt.Printf("Test Accuracy: %.2f%% (%d/%d)\n", testAccuracy, correct, len(testImages))
	fmt.Println()

	// Save model
	fmt.Println("Saving model...")
	if err := cnnNetwork.Save("models/cnn_mnist.json"); err != nil {
		log.Fatal(err)
	}
	fmt.Println("Model saved to models/cnn_mnist.json")
	fmt.Println()

	// Show some predictions
	fmt.Println("Sample predictions:")
	for i := 0; i < 10; i++ {
		predicted := cnnNetwork.Predict(testImages[i])
		fmt.Printf("  Image %d: Predicted=%d, Actual=%d %s\n",
			i, predicted, testLabels[i],
			map[bool]string{true: "✓", false: "✗"}[predicted == testLabels[i]])
	}
}
