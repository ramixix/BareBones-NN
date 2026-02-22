package cnn

import (
	"math"
	"math/rand"
	"time"
)

type Conv2DLayer struct {
	// Hyperparameters
	InputChannels  int
	OutputChannels int
	KernelSize     int
	Stride         int
	Padding        int

	// Learnable parameters
	Filters []float64 // Kernel, Shape: [OutputChannels, InputChannels, KernelSize, KernelSize]
	Biases  []float64 // Shape: [OutputChannels]

	// For backpropagation
	LastInput  *Tensor4D
	LastOutput *Tensor4D

	// Gradients (for later)
	FilterGrads []float64
	BiasGrads   []float64
}

func NewConv2DLayer(inputChannels, outputChannels, kernelSize, stride, padding int) *Conv2DLayer {
	randomGenerator := rand.New(rand.NewSource(time.Now().UnixNano()))

	// Biases by default initialize to zero (standard practice)
	var biases []float64 = make([]float64, outputChannels)
	var filters []float64 = make([]float64, outputChannels*inputChannels*kernelSize*kernelSize)

	// `He initialization`: good for ReLU activations
	stddev := math.Sqrt(2.0 / float64(inputChannels*kernelSize*kernelSize))
	for i := range filters {
		filters[i] = randomGenerator.NormFloat64() * stddev
	}

	return &Conv2DLayer{
		InputChannels:  inputChannels,
		OutputChannels: outputChannels,
		KernelSize:     kernelSize,
		Stride:         stride,
		Padding:        padding,
		Filters:        filters,
		Biases:         biases,
	}
}

// Get Height and Width (row and column) of what would be the output after multiply input with kernel
func (c *Conv2DLayer) GetOutputDimensions(inputHeight, inputWidth int) (outputHeight, outputWidth int) {
	outputHeight = ((inputHeight + 2*c.Padding - c.KernelSize) / c.Stride) + 1
	outputWidth = ((inputWidth + 2*c.Padding - c.KernelSize) / c.Stride) + 1
	return outputHeight, outputWidth
}

// Filters are stored as: [outChannel][inChannel][kernelRow][kernelCol]
func (c *Conv2DLayer) GetFilterWeight(outputChannel, inputChannel, row, col int) float64 {
	outChannelIndex := outputChannel * (c.InputChannels * c.KernelSize * c.KernelSize)
	inChannelIndex := inputChannel * (c.KernelSize * c.KernelSize)
	weightIndex := row*c.KernelSize + col

	return c.Filters[outChannelIndex+inChannelIndex+weightIndex]
}

// Access filter weights. Filters are stored as: [outChannel][inChannel][kernelRow][kernelCol]
func (c *Conv2DLayer) getFilter(outChannel, inChannel, row, col int) float64 {
	index := outChannel*(c.InputChannels*c.KernelSize*c.KernelSize) +
		inChannel*(c.KernelSize*c.KernelSize) +
		row*c.KernelSize +
		col
	return c.Filters[index]
}

// Set filter gradient
func (c *Conv2DLayer) addToFilterGrad(outChannel, inChannel, row, col int, val float64) {
	index := outChannel*(c.InputChannels*c.KernelSize*c.KernelSize) +
		inChannel*(c.KernelSize*c.KernelSize) +
		row*c.KernelSize +
		col
	c.FilterGrads[index] += val
}

// Forward propagation
func (c *Conv2DLayer) Forward(input *Tensor4D) *Tensor4D {
	// Store input for backpropagation
	c.LastInput = input

	outHeight, outWidth := c.GetOutputDimensions(input.Height, input.Width)
	var output *Tensor4D = NewTensor4D(input.BatchSize, c.OutputChannels, outHeight, outWidth)

	// For each sample in batch
	// For each output channel (filter)
	// For each output position
	// Perform convolution: sum over all input channels and Apply the kernel

	for batchIndex := 0; batchIndex < input.BatchSize; batchIndex++ {
		for outChanIndex := 0; outChanIndex < c.OutputChannels; outChanIndex++ {

			for outRow := 0; outRow < outHeight; outRow++ {
				for outCol := 0; outCol < outWidth; outCol++ {
					// Calculate the receptive field position in input
					inputRowStart := outRow*c.Stride - c.Padding
					inputColStart := outCol*c.Stride - c.Padding

					sum := 0.0
					for channelIndex := 0; channelIndex < input.Channels; channelIndex++ {
						for kRow := 0; kRow < c.KernelSize; kRow++ {
							for kCol := 0; kCol < c.KernelSize; kCol++ {
								inRow := inputRowStart + kRow
								inCol := inputColStart + kCol

								inputValue := input.GetPaddedInput(batchIndex, channelIndex, inRow, inCol)
								kernelValue := c.GetFilterWeight(outChanIndex, channelIndex, kRow, kCol)

								sum += inputValue * kernelValue
							}
						}
					}
					sum += c.Biases[outChanIndex]

					output.SetUnsafe(batchIndex, outChanIndex, outRow, outCol, sum)
				}
			}
		}
	}

	// Store input for backpropagation
	c.LastOutput = output
	return output
}

// Backward propagation through Conv2D layer
// This computes three things:
// 1. Gradients for filter weights (FilterGrads)
// 2. Gradients for biases (BiasGrads)
// 3. Gradients for input (to pass to previous layer)
func (c *Conv2DLayer) Backward(gradOutput *Tensor4D) *Tensor4D {
	// Initialize gradient arrays
	c.FilterGrads = make([]float64, len(c.Filters))
	c.BiasGrads = make([]float64, len(c.Biases))

	// Create gradient tensor for input
	gradInput := NewTensor4D(
		c.LastInput.BatchSize,
		c.InputChannels,
		c.LastInput.Height,
		c.LastInput.Width,
	)

	// ========================================================================
	// PART 1: BIAS GRADIENTS
	// ========================================================================
	// Bias gradient = sum of all gradOutput values for each output channel
	// Intuition: Each bias affects all spatial positions of its output channel
	// So its gradient is the sum of all those position's gradients

	for outC := 0; outC < c.OutputChannels; outC++ {
		sum := 0.0
		for b := 0; b < gradOutput.BatchSize; b++ {
			for h := 0; h < gradOutput.Height; h++ {
				for w := 0; w < gradOutput.Width; w++ {
					sum += gradOutput.AtUnsafe(b, outC, h, w)
				}
			}
		}
		c.BiasGrads[outC] = sum
	}

	// ========================================================================
	// PART 2: FILTER GRADIENTS
	// ========================================================================
	// Filter gradient = convolution between input and gradOutput
	//
	// Intuition: During forward pass, we did:
	//   output = input ⊗ filter
	// Where ⊗ is convolution
	//
	// By chain rule, to get dL/dFilter:
	//   dL/dFilter = input ⊗ (dL/dOutput)
	//
	// We convolve the input with the output gradient to get filter gradient

	for outC := 0; outC < c.OutputChannels; outC++ {
		for inC := 0; inC < c.InputChannels; inC++ {
			for kRow := 0; kRow < c.KernelSize; kRow++ {
				for kCol := 0; kCol < c.KernelSize; kCol++ {
					grad := 0.0

					// For each position in output
					for b := 0; b < gradOutput.BatchSize; b++ {
						for outRow := 0; outRow < gradOutput.Height; outRow++ {
							for outCol := 0; outCol < gradOutput.Width; outCol++ {
								// Calculate corresponding input position
								inRowStart := outRow*c.Stride - c.Padding
								inColStart := outCol*c.Stride - c.Padding

								inRow := inRowStart + kRow
								inCol := inColStart + kCol

								// Get input value (0 if in padding region)
								inputVal := c.LastInput.GetPaddedInput(b, inC, inRow, inCol)

								// Get gradient from output
								outputGrad := gradOutput.AtUnsafe(b, outC, outRow, outCol)

								// Accumulate: filter_grad = input * output_grad
								grad += inputVal * outputGrad
							}
						}
					}

					c.addToFilterGrad(outC, inC, kRow, kCol, grad)
				}
			}
		}
	}

	// ========================================================================
	// PART 3: INPUT GRADIENTS (HARDEST PART!)
	// ========================================================================
	// Input gradient = "full convolution" of gradOutput with ROTATED filters
	//
	// Intuition: Each output position was computed from multiple input positions
	// We need to distribute the gradient back to all those input positions
	//
	// This is done by:
	// 1. Rotating the filter 180 degrees (flip both rows and columns)
	// 2. Performing a "full convolution" (with appropriate padding)
	//
	// Why rotate? Because convolution is actually cross-correlation in CNNs
	// and we need true convolution for the backward pass

	for b := 0; b < gradOutput.BatchSize; b++ {
		for inC := 0; inC < c.InputChannels; inC++ {
			// For each position in the input
			for inRow := 0; inRow < c.LastInput.Height; inRow++ {
				for inCol := 0; inCol < c.LastInput.Width; inCol++ {
					grad := 0.0

					// Sum contributions from all output channels and positions
					for outC := 0; outC < c.OutputChannels; outC++ {
						// For each output position that this input position contributed to
						for outRow := 0; outRow < gradOutput.Height; outRow++ {
							for outCol := 0; outCol < gradOutput.Width; outCol++ {
								// Calculate where this output position's receptive field starts
								inRowStart := outRow*c.Stride - c.Padding
								inColStart := outCol*c.Stride - c.Padding

								// Check if current input position (inRow, inCol) is within
								// this output position's receptive field
								kRow := inRow - inRowStart
								kCol := inCol - inColStart

								// Check bounds: must be within kernel
								if kRow >= 0 && kRow < c.KernelSize &&
									kCol >= 0 && kCol < c.KernelSize {

									// Get the filter weight (NO rotation needed in this formulation)
									filterVal := c.getFilter(outC, inC, kRow, kCol)

									// Get the output gradient
									outputGrad := gradOutput.AtUnsafe(b, outC, outRow, outCol)

									// Accumulate
									grad += filterVal * outputGrad
								}
							}
						}
					}

					gradInput.SetUnsafe(b, inC, inRow, inCol, grad)
				}
			}
		}
	}

	return gradInput
}

func (c *Conv2DLayer) Backward2(dOut *Tensor4D) *Tensor4D {
	input := c.LastInput

	// Initialize gradients
	dInput := NewTensor4D(
		input.BatchSize,
		input.Channels,
		input.Height,
		input.Width,
	)

	c.FilterGrads = make([]float64, len(c.Filters))
	c.BiasGrads = make([]float64, len(c.Biases))

	outHeight := dOut.Height
	outWidth := dOut.Width

	for b := 0; b < input.BatchSize; b++ {
		for oc := 0; oc < c.OutputChannels; oc++ {
			for outRow := 0; outRow < outHeight; outRow++ {
				for outCol := 0; outCol < outWidth; outCol++ {

					gradOut := dOut.AtUnsafe(b, oc, outRow, outCol)

					// Bias gradient
					c.BiasGrads[oc] += gradOut

					inRowStart := outRow*c.Stride - c.Padding
					inColStart := outCol*c.Stride - c.Padding

					for ic := 0; ic < c.InputChannels; ic++ {
						for kRow := 0; kRow < c.KernelSize; kRow++ {
							for kCol := 0; kCol < c.KernelSize; kCol++ {

								inRow := inRowStart + kRow
								inCol := inColStart + kCol

								inputVal := input.GetPaddedInput(b, ic, inRow, inCol)
								filterIdx :=
									oc*(c.InputChannels*c.KernelSize*c.KernelSize) +
										ic*(c.KernelSize*c.KernelSize) +
										kRow*c.KernelSize + kCol

								// ∂L/∂W
								c.FilterGrads[filterIdx] += gradOut * inputVal

								// ∂L/∂X
								prev := dInput.AtUnsafe(b, ic, inRow, inCol)
								dInput.SetUnsafe(
									b, ic, inRow, inCol,
									prev+gradOut*c.Filters[filterIdx],
								)
							}
						}
					}

				}
			}
		}
	}

	return dInput
}
