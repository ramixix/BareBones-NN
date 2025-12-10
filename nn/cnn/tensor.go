package cnn

import "errors"

// 1. `NewTensor4D(batch, channels, height, width int) *Tensor4D` - Constructor
// 2. `(t *Tensor4D) At(b, c, h, w int) float64` - Get value at index
// 3. `(t *Tensor4D) Set(b, c, h, w int, val float64)` - Set value at index
// 4. `(t *Tensor4D) Size() int` - Total number of elements

func NewTensor4D(batch int, channels int, height int, width int) *Tensor4D {

	var sahpe [4]int = [4]int{batch, channels, height, width}
	var data []float64 = make([]float64, width*height*channels*batch)
	return &Tensor4D{
		Data:      data,
		Shape:     sahpe,
		BatchSize: batch,
		Channels:  channels,
		Height:    height,
		Width:     width,
	}
}

func (t *Tensor4D) At(batch int, channel int, height int, width int) (float64, error) {
	batchIndex := batch * (t.Channels * t.Height * t.Width)
	channelIndex := channel * (t.Height * t.Width)
	itemIndex := height*t.Width + width

	index := batchIndex + channelIndex + itemIndex

	var err error = nil
	if index >= len(t.Data) || index < 0 {
		err = errors.New("index out of bounds")
		return 0.0, err
	}

	return t.Data[index], err
}

func (t *Tensor4D) Set(batch, channel, height, width int, val float64) error {
	batchIndex := batch * (t.Channels * t.Height * t.Width)
	channelIndex := channel * (t.Height * t.Width)
	itemIndex := height*t.Width + width

	index := batchIndex + channelIndex + itemIndex

	if index >= len(t.Data) || index < 0 {
		return errors.New("index out of bounds")
	}

	t.Data[index] = val
	return nil
}

func (t *Tensor4D) Size() int {
	return t.BatchSize * t.Channels * t.Height * t.Width
}

// Helper: Get value without error (panics if out of bounds - use for internal operations)
// used when padding is used
func (t *Tensor4D) AtUnsafe(batch, channel, height, width int) float64 {
	index := batch*(t.Channels*t.Height*t.Width) +
		channel*(t.Height*t.Width) +
		height*t.Width +
		width
	return t.Data[index]
}

// Helper: Set value without error (panics if out of bounds - use for internal operations)
// used when padding is used
func (t *Tensor4D) SetUnsafe(batch, channel, height, width int, val float64) {
	index := batch*(t.Channels*t.Height*t.Width) +
		channel*(t.Height*t.Width) +
		height*t.Width +
		width
	t.Data[index] = val
}

// Get value when we consider padding is added.
func (t *Tensor4D) GetPaddedInput(batch, channel, row, col int) float64 {
	if row < 0 || row >= t.Height || col < 0 || col >= t.Width {
		return 0.0
	}
	return t.AtUnsafe(batch, channel, row, col)
}
