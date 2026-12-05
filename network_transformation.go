package neuraljgo

import "fmt"

// OutputTransformTypeID identifies a built-in branch output transform.
type OutputTransformTypeID string

const (
	// SoftmaxOutputTransformTypeID identifies the Softmax output transform.
	SoftmaxOutputTransformTypeID OutputTransformTypeID = "softmax"
)

// OutputTransform converts a terminal branch's raw output into its prediction.
// It is applied by Predict only and is not part of the differentiable computation
// used by Learn.
type OutputTransform interface {
	Apply(input *Tensor) (*Tensor, error)
	TypeID() OutputTransformTypeID
}

// SoftmaxOutputTransform converts logits into a probability distribution.
//
// During learning, SoftmaxCrossEntropyLoss is applied directly to the branch's
// raw logits. This transform is applied only when Predict returns the branch's
// output, so its derivative is not part of backpropagation.
type SoftmaxOutputTransform struct{}

// NewSoftmaxOutputTransform creates a Softmax output transform.
func NewSoftmaxOutputTransform() *SoftmaxOutputTransform {
	return &SoftmaxOutputTransform{}
}

func (SoftmaxOutputTransform) TypeID() OutputTransformTypeID {
	return SoftmaxOutputTransformTypeID
}

func (SoftmaxOutputTransform) Apply(input *Tensor) (*Tensor, error) {
	if input == nil {
		return nil, fmt.Errorf("%w: Softmax output transform input is nil", ErrInvalidInput)
	}
	output, err := input.Softmax()
	if err != nil {
		return nil, fmt.Errorf("Softmax output transform: %w", err)
	}
	return output, nil
}

// NewOutputTransformByTypeID creates a built-in output transform by type ID.
func NewOutputTransformByTypeID(typeID OutputTransformTypeID) (OutputTransform, error) {
	switch typeID {
	case SoftmaxOutputTransformTypeID:
		return NewSoftmaxOutputTransform(), nil
	default:
		return nil, fmt.Errorf("%w: unknown output transform type ID %q", ErrInvalidBranch, typeID)
	}
}

var _ OutputTransform = (*SoftmaxOutputTransform)(nil)
