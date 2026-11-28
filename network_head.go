package neuraljgo

import "fmt"

type HeadID string

// Predefined output-head identifiers. They do not impose a configuration
// on the corresponding output head.
const (
	OutputHead         HeadID = "output"
	PolicyHead         HeadID = "policy"
	ValueHead          HeadID = "value"
	ClassificationHead HeadID = "classification"
	RegressionHead     HeadID = "regression"
)

// Head represents an optional named output of a branch.
// It does not own layers; the referenced Branch owns the computation.
type Head struct {
	Branch         *Branch
	Transformation Transformation

	loss Loss
}

// NewHeadForBranch creates an output head associated with branch.
func NewHeadForBranch(branch *Branch) *Head {
	return &Head{Branch: branch}
}

// NewHead creates an unassociated output head.
// Deprecated: use NewHeadForBranch and provide its branch.
func NewHead() *Head {
	return NewHeadForBranch(nil)
}

// SetTransformation configures the transformation applied to the branch output.
func (h *Head) SetTransformation(transformation Transformation) {
	if h != nil {
		h.Transformation = transformation
	}
}

// SoftmaxTransformation reports whether this output head uses a softmax transformation.
func (h *Head) SoftmaxTransformation() bool {
	if h == nil {
		return false
	}
	switch h.Transformation.(type) {
	case SoftmaxTransformation, *SoftmaxTransformation:
		return true
	default:
		return false
	}
}

// SetLoss sets the default loss used when a learning objective does not
// supply an explicit loss.
func (h *Head) SetLoss(loss Loss) {
	if h != nil {
		h.loss = loss
	}
}

// Loss returns the default loss configured for this output head.
func (h *Head) Loss() Loss {
	if h == nil {
		return nil
	}
	return h.loss
}

// Forward transforms the raw branch output when a transformation is configured.
func (h *Head) Forward(input *Tensor, storeTrainingCache bool) (*Tensor, error) {
	if h == nil {
		return nil, fmt.Errorf("%w: output head is nil", ErrInvalidOutputHead)
	}
	if input == nil {
		return nil, fmt.Errorf("%w: output head input is nil", ErrInvalidInput)
	}
	if h.Transformation == nil {
		return input.Clone(), nil
	}
	return h.Transformation.Transform(input, storeTrainingCache)
}

// Backward propagates a gradient through the configured transformation.
// Without a transformation, the gradient is returned unchanged.
func (h *Head) Backward(outputGrad *Tensor) (*Tensor, error) {
	if h == nil {
		return nil, fmt.Errorf("%w: output head is nil", ErrInvalidOutputHead)
	}
	if outputGrad == nil {
		return nil, fmt.Errorf("%w: output head gradient is nil", ErrInvalidInput)
	}
	if h.Transformation == nil {
		return outputGrad.Clone(), nil
	}

	transformation, ok := h.Transformation.(DifferentiableTransformation)
	if !ok {
		return nil, fmt.Errorf("%w: transformation %q does not support backward propagation", ErrInvalidOutputHead, h.Transformation.TypeID())
	}
	return transformation.Backward(outputGrad)
}

// Reset clears the state of the head's transformation.
func (h *Head) Reset() {
	if h != nil && h.Transformation != nil {
		h.Transformation.Reset()
	}
}
