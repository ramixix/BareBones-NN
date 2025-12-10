package cnn

const (
	BatchDim   = 0
	ChannelDim = 1
	HeightDim  = 2
	WidthDim   = 3
) // myTensor.Shape[ChannelDim] instead of myTensor.Shape[1]

// Tensor4D represents a 4D tensor (batch, channels, height, width). Standard format for CNN.
type Tensor4D struct {
	Data      []float64
	BatchSize int
	Channels  int
	Height    int
	Width     int
	Shape     [4]int // [batch_size, channels, height, width]

}

// Tensor2D represents 2D data (for fully connected layers)
type Tensor2D struct {
	Data  []float64
	Shape [2]int // [batch_size, features]
}
