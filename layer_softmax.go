package neuraljgo

import "fmt"

// SoftmaxLayer implements the Softmax activation as an ordinary neural network layer.
//
// It may be placed anywhere in a branch layer stack, but the output layer is the most usual.
// It participates in both forward and backward propagation and has no special relationship with Loss.
//
// Softmax preserves the number of elements. Its input and output sizes are therefore equal.
type SoftmaxLayer struct {
	inputSize int

	trainingCache *TrainingCache // Input is used for storing logits.
}

func NewSoftmaxLayer(inputSize int) (*SoftmaxLayer, error) {
	if inputSize <= 0 {
		return nil, fmt.Errorf("softmax layer input size must be higher than zero")
	}

	return &SoftmaxLayer{
		inputSize:     inputSize,
		trainingCache: nil,
	}, nil
}

func (l *SoftmaxLayer) Forward(input *Tensor) (*Tensor, error) {
	return l.forward(input)
}

func (l *SoftmaxLayer) forward(input *Tensor) (*Tensor, error) {
	if input == nil {
		return nil, fmt.Errorf("softmax layer forward: input tensor is nil")
	}

	if !input.Shape().Equal(l.InputShape()) {
		return nil, fmt.Errorf(
			"softmax layer forward: input shape mismatch: expected %v, got %v",
			l.InputShape(), input.Shape(),
		)
	}

	if input.DataSize() != l.inputSize {
		return nil, fmt.Errorf(
			"softmax layer forward: input data size mismatch: expected %d, got %d",
			l.inputSize, input.DataSize(),
		)
	}

	output, err := input.Softmax()
	if err != nil {
		return nil, fmt.Errorf("softmax layer forward: %w", err)
	}

	return output, nil
}
func (l *SoftmaxLayer) forwardWithTrainingCache(input *Tensor) (*Tensor, error) {
	l.clearTrainingCache()

	output, err := l.forward(input)
	if err != nil {
		return nil, err
	}

	l.trainingCache = &TrainingCache{
		Input:  input.Clone(),
		Output: output.Clone(),
	}

	return output, nil
}

func (l *SoftmaxLayer) backward(outputGrad *Tensor) (*Tensor, error) {
	if l.trainingCache == nil || l.trainingCache.Input == nil || l.trainingCache.Output == nil {
		return nil, fmt.Errorf("softmax layer backward: training cache is empty")
	}

	if outputGrad == nil {
		return nil, fmt.Errorf("softmax layer backward: output gradient tensor is nil")
	}

	if !outputGrad.Shape().Equal(l.OutputShape()) {
		return nil, fmt.Errorf(
			"softmax layer backward: gradient shape mismatch: expected %v, got %v",
			l.OutputShape(), outputGrad.Shape(),
		)
	}

	if outputGrad.DataSize() != l.inputSize {
		return nil, fmt.Errorf(
			"softmax layer backward: gradient data size mismatch: expected %d, got %d",
			l.inputSize, outputGrad.DataSize(),
		)
	}

	cachedOutputVector, err := l.trainingCache.Output.Vector()
	if err != nil {
		return nil, err
	}

	outputGradVector, err := outputGrad.Vector()
	if err != nil {
		return nil, err
	}

	var dot float64
	for i := range l.inputSize {
		dot += outputGradVector[i] * cachedOutputVector[i]
	}

	inputGradVector := make([]float64, l.inputSize)
	for i := range l.inputSize {
		inputGradVector[i] = cachedOutputVector[i] * (outputGradVector[i] - dot)
	}

	return NewVector(inputGradVector), nil
}

func (l *SoftmaxLayer) applyGradients(_ Optimizer) error {
	return nil
}

func (l *SoftmaxLayer) Specification() *ModelLayerSpecificationDTO {
	return &ModelLayerSpecificationDTO{
		TypeID:      SoftmaxLayerTypeID,
		InputShape:  l.InputShape(),
		OutputShape: l.OutputShape(),
		Activation:  nil,
		Initializer: nil,
	}
}

func (l *SoftmaxLayer) Parameters() *ModelLayerParametersDTO {
	return &ModelLayerParametersDTO{}
}

func (l *SoftmaxLayer) restoreParameters(*ModelLayerParametersDTO) error {
	return nil
}

func (l *SoftmaxLayer) InputShape() Shape {
	return NewShape(l.inputSize)
}

func (l *SoftmaxLayer) OutputShape() Shape {
	return NewShape(l.inputSize)
}

func (l *SoftmaxLayer) clearTrainingCache() {
	l.trainingCache = nil
}

func (l *SoftmaxLayer) reset() error {
	l.clearTrainingCache()

	return nil
}

var _ Layer = (*SoftmaxLayer)(nil)
