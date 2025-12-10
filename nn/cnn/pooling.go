package cnn

import "math"

type MaxPool2DLayer struct {
	PoolSize int
	Stride   int

	// For backpropagation: store which positions had max values
	LastInput  *Tensor4D
	MaxIndices []int // Flattened array of max position indices
}

func NewMaxPool2DLayer(poolsize, stride int) *MaxPool2DLayer {
	return &MaxPool2DLayer{PoolSize: poolsize, Stride: stride}
}

func (p *MaxPool2DLayer) GetOutputDimensions(inputHeight, inputWidth int) (int, int) {
	outputHeight := ((inputHeight - p.PoolSize) / p.Stride) + 1
	outputWidth := ((inputWidth - p.PoolSize) / p.Stride) + 1
	return outputHeight, outputWidth
}

func (p *MaxPool2DLayer) Forward(input *Tensor4D) *Tensor4D {
	p.LastInput = input

	outHeight, outWidth := p.GetOutputDimensions(input.Height, input.Width)
	output := NewTensor4D(input.BatchSize, input.Channels, outHeight, outWidth)

	// Store max indices for backprop
	p.MaxIndices = make([]int, output.Size()*2) // Store (row, col) for each output position
	indexPos := 0

	for batchIndex := 0; batchIndex < input.BatchSize; batchIndex++ {
		for chanIndex := 0; chanIndex < input.Channels; chanIndex++ {
			for outRow := 0; outRow < outHeight; outRow++ {
				for outCol := 0; outCol < outWidth; outCol++ {
					inStartRow := outRow * p.Stride
					inStartCol := outCol * p.Stride

					maxValue := math.Inf(-1)
					maxRow, maxCol := 0, 0

					for pRow := 0; pRow < p.PoolSize; pRow++ {
						for pCol := 0; pCol < p.PoolSize; pCol++ {
							inRow := inStartRow + pRow
							inCol := inStartCol + pCol

							value := input.AtUnsafe(batchIndex, chanIndex, inRow, inCol)
							if value > maxValue {
								maxValue = value
								maxRow = inRow
								maxCol = inCol
							}
						}
					}
					output.SetUnsafe(batchIndex, chanIndex, outRow, outCol, maxValue)

					// Store max position for backprop
					p.MaxIndices[indexPos] = maxRow
					p.MaxIndices[indexPos+1] = maxCol
					indexPos += 2

				}
			}
		}
	}

	return output
}
