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
