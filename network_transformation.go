package neuraljgo

import "fmt"

// TransformationTypeID identifies an output-head transformation.
type TransformationTypeID string

const (
	// SoftmaxTransformationTypeID identifies the softmax output transformation.
	SoftmaxTransformationTypeID TransformationTypeID = "softmax"
)

// Transformation converts a branch's raw output into an output-head value.
// Transformations are specific to output heads. Use an ordinary Layer when
// the same operation must be part of a branch's sequential computation.
type Transformation interface {
	Transform(input *Tensor, storeTrainingCache bool) (*Tensor, error)
	TypeID() TransformationTypeID
	Reset()
}

// DifferentiableTransformation can propagate gradients through a transformation.
type DifferentiableTransformation interface {
	Transformation
	Backward(outputGrad *Tensor) (*Tensor, error)
}

// SoftmaxTransformation converts logits into a probability distribution.
type SoftmaxTransformation struct {
	trainingCache *TrainingCache
}

// NewSoftmaxTransformation creates a softmax output transformation.
func NewSoftmaxTransformation() *SoftmaxTransformation {
	return &SoftmaxTransformation{}
}

func (t *SoftmaxTransformation) TypeID() TransformationTypeID {
	return SoftmaxTransformationTypeID
}

func (t *SoftmaxTransformation) Transform(input *Tensor, storeTrainingCache bool) (*Tensor, error) {
	t.Reset()
	if input == nil {
		return nil, fmt.Errorf("%w: softmax transformation input is nil", ErrInvalidInput)
	}

	output, err := input.Softmax()
	if err != nil {
		return nil, fmt.Errorf("softmax transformation: %w", err)
	}

	if storeTrainingCache {
		t.trainingCache = &TrainingCache{
			Input:  input.Clone(),
			Output: output.Clone(),
		}
	}
	return output, nil
}

func (t *SoftmaxTransformation) Backward(outputGrad *Tensor) (*Tensor, error) {
	if t.trainingCache == nil || t.trainingCache.Output == nil {
		return nil, fmt.Errorf("softmax transformation backward: training cache is empty")
	}
	if outputGrad == nil {
		return nil, fmt.Errorf("%w: softmax transformation output gradient is nil", ErrInvalidInput)
	}
	if !outputGrad.Shape().Equal(t.trainingCache.Output.Shape()) {
		return nil, fmt.Errorf(
			"softmax transformation backward: gradient shape mismatch: expected %v, got %v",
			t.trainingCache.Output.Shape(), outputGrad.Shape(),
		)
	}

	output, err := t.trainingCache.Output.Vector()
	if err != nil {
		return nil, err
	}
	gradient, err := outputGrad.Vector()
	if err != nil {
		return nil, err
	}

	var dot float64
	for i := range output {
		dot += gradient[i] * output[i]
	}

	inputGradient := make([]float64, len(output))
	for i := range output {
		inputGradient[i] = output[i] * (gradient[i] - dot)
	}
	return NewVector(inputGradient), nil
}

func (t *SoftmaxTransformation) Reset() {
	t.trainingCache = nil
}

// NewTransformationByTypeID creates a built-in transformation by type ID.
func NewTransformationByTypeID(typeID TransformationTypeID) (Transformation, error) {
	switch typeID {
	case SoftmaxTransformationTypeID:
		return NewSoftmaxTransformation(), nil
	default:
		return nil, fmt.Errorf("%w: unknown transformation type ID %q", ErrInvalidOutputHead, typeID)
	}
}

var (
	_ Transformation               = (*SoftmaxTransformation)(nil)
	_ DifferentiableTransformation = (*SoftmaxTransformation)(nil)
)
