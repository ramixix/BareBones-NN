package cnn

import (
	"fmt"
	"testing"
)

func TestConvLayer(t *testing.T) {
	// Create a simple 5x5 input with 1 channel
	input := NewTensor4D(1, 1, 5, 5)

	// Fill with simple pattern
	for h := 0; h < 5; h++ {
		for w := 0; w < 5; w++ {
			input.SetUnsafe(0, 0, h, w, float64(h*5+w))
		}
	}

	// Create a 3x3 conv layer with 2 output channels
	conv := NewConv2DLayer(1, 2, 3, 1, 0)

	// Forward pass
	output := conv.Forward(input)

	// Check output dimensions: (5 - 3 + 2*0)/1 + 1 = 3
	if output.Height != 3 || output.Width != 3 {
		t.Errorf("Expected 3x3 output, got %dx%d", output.Height, output.Width)
	}

	fmt.Printf("Output shape: %d x %d x %d\n", output.Channels, output.Height, output.Width)
}

func TestMaxPool(t *testing.T) {
	input := NewTensor4D(1, 1, 4, 4)

	// Fill with values
	vals := []float64{
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12,
		13, 14, 15, 16,
	}

	for i, v := range vals {
		h, w := i/4, i%4
		input.SetUnsafe(0, 0, h, w, v)
	}

	pool := NewMaxPool2DLayer(2, 2)
	output := pool.Forward(input)

	// Should be 2x2 output with max values from each quadrant
	expected := []float64{6, 8, 14, 16}

	for i, exp := range expected {
		h, w := i/2, i%2
		got := output.AtUnsafe(0, 0, h, w)
		if got != exp {
			t.Errorf("Position [%d,%d]: expected %.0f, got %.0f", h, w, exp, got)
		}
	}
}
