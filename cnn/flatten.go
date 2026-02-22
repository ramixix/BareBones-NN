package cnn

func Flatten(input *Tensor4D) *Tensor2D {
	batchSize := input.BatchSize
	features := input.Channels * input.Height * input.Width

	output := &Tensor2D{
		Data:  make([]float64, batchSize*features),
		Shape: [2]int{batchSize, features},
	}

	for b := 0; b < batchSize; b++ {
		for c := 0; c < input.Channels; c++ {
			for h := 0; h < input.Height; h++ {
				for w := 0; w < input.Width; w++ {
					val := input.AtUnsafe(b, c, h, w)
					outIdx := b*features + c*(input.Height*input.Width) + h*input.Width + w
					output.Data[outIdx] = val
				}
			}
		}
	}

	return output
}
