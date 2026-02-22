package data

import (
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

func loadMNISTImages(imagesPath string) ([][]float64, error) {
	file, err := os.Open(imagesPath)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var reader io.Reader = file

	// if file has suffix of .gz
	// we could use `strings.HasSuffix` function also which would do the same
	if len(imagesPath) > 3 && imagesPath[len(imagesPath)-3:] == ".gz" {
		gzReader, err := gzip.NewReader(file)
		if err != nil {
			return nil, err
		}
		defer gzReader.Close()
		reader = gzReader
	}

	var magic, numImages, rows, cols int32
	// first check the magic number and if it is 2051. then precced with reading image information and data
	if err := binary.Read(reader, binary.BigEndian, &magic); err != nil {
		return nil, err
	}
	if magic != 2051 {
		return nil, fmt.Errorf("[Error] Invalid magic number of file %s (magic number: %d)", imagesPath, magic)
	}
	binary.Read(reader, binary.BigEndian, &numImages)
	binary.Read(reader, binary.BigEndian, &rows)
	binary.Read(reader, binary.BigEndian, &cols)

	fmt.Printf("Loading %d images (%dx%d)...\n", numImages, rows, cols)

	images := make([][]float64, numImages)
	eachImageSize := int(rows * cols)
	pixels := make([]byte, eachImageSize)

	for imgIndex := range numImages {
		images[imgIndex] = make([]float64, eachImageSize)
		_, err := io.ReadFull(reader, pixels)
		if err != nil {
			return nil, err
		}
		for pxIndex, pxValue := range pixels {
			images[imgIndex][pxIndex] = float64(pxValue) / 255.0 // Normalize to [0, 1]
		}
	}

	return images, nil
}

func loadMNISTLabels(labelsPath string) ([]int, error) {
	file, err := os.Open(labelsPath)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var reader io.Reader = file

	if len(labelsPath) > 3 && labelsPath[len(labelsPath)-3:] == ".gz" {
		gzReader, err := gzip.NewReader(file)
		if err != nil {
			return nil, err
		}
		defer gzReader.Close()
		reader = gzReader
	}

	var magic, numLabels int32
	if err := binary.Read(reader, binary.BigEndian, &magic); err != nil {
		return nil, err
	}
	if magic != 2049 {
		return nil, fmt.Errorf("[Error] Invalid magic number of file %s (magic number: %d)", labelsPath, magic)
	}

	binary.Read(reader, binary.BigEndian, &numLabels)
	fmt.Printf("Loading %d labels...\n", numLabels)

	labels := make([]int, numLabels)
	labelBytes := make([]byte, numLabels)

	if _, err := io.ReadFull(reader, labelBytes); err != nil {
		return nil, err
	}

	for index, label := range labelBytes {
		labels[index] = int(label)
	}

	return labels, nil
}

func LoadMNIST(imagesPath, labelsPath string) ([][]float64, []int, error) {
	images, err := loadMNISTImages(imagesPath)
	if err != nil {
		return nil, nil, fmt.Errorf("[Error] While reading MNIST images: %v", err)
	}

	lables, err := loadMNISTLabels(labelsPath)
	if err != nil {
		return nil, nil, fmt.Errorf("[Error] While reading MNIST labels: %v", err)
	}

	if len(lables) != len(images) {
		return nil, nil, fmt.Errorf("[Error] Length of Images != Lenght of lables (Images: %d  | Labels: %d)", len(images), len(lables))
	}

	return images, lables, nil
}
