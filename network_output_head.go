package neuraljgo

import (
	"fmt"
	"math"
)

// OutputHeadID identifies an output head in a Network.
type OutputHeadID string

// Predefined output-head identifiers.
const (
	DefaultOutputHeadID       OutputHeadID = "output"
	PolicyOutputHeadID         OutputHeadID = "policy"
	ValueOutputHeadID          OutputHeadID = "value"
	ClassificationOutputHeadID OutputHeadID = "classification"
	RegressionOutputHeadID     OutputHeadID = "regression"
)

// OutputHeadOption configures an OutputHead during construction or registration.
type OutputHeadOption func(*OutputHead) error

// WithLoss configures the loss used when learning from this output head.
func WithLoss(loss Loss) OutputHeadOption {
	return func(head *OutputHead) error {
		return head.SetLoss(loss)
	}
}

// WithLossWeight configures the contribution of this output head's loss
// to the total learning objective and its gradient.
func WithLossWeight(weight float64) OutputHeadOption {
	return func(head *OutputHead) error {
		return head.WithLossWeight(weight)
	}
}

// WithTransformation configures the transformation applied to the branch output.
func WithTransformation(transformation Transformation) OutputHeadOption {
	return func(head *OutputHead) error {
		return head.SetTransformation(transformation)
	}
}

// WithSoftmaxTransformation configures the output head to apply Softmax to its branch output.
func WithSoftmaxTransformation() OutputHeadOption {
	return WithTransformation(NewSoftmaxTransformation())
}

// OutputHead is an optional named output of a Branch.
// The branch owns the computation; the output head owns its output transformation
// and learning configuration.
type OutputHead struct {
	Branch         *Branch
	Transformation Transformation

	loss       Loss
	lossWeight float64
}

// NewOutputHead creates an output head for branch and applies its options.
// Its loss weight defaults to 1.
func NewOutputHead(branch *Branch, options ...OutputHeadOption) (*OutputHead, error) {
	if branch == nil {
		return nil, fmt.Errorf("%w: output head branch is nil", ErrInvalidBranch)
	}

	head := &OutputHead{
		Branch:     branch,
		lossWeight: 1,
	}
	if err := head.Configure(options...); err != nil {
		return nil, err
	}
	return head, nil
}

// Configure applies output-head options in order.
func (h *OutputHead) Configure(options ...OutputHeadOption) error {
	if h == nil {
		return fmt.Errorf("%w: output head is nil", ErrInvalidOutputHead)
	}
	for _, option := range options {
		if option == nil {
			return fmt.Errorf("%w: output head option is nil", ErrInvalidInput)
		}
		if err := option(h); err != nil {
			return err
		}
	}
	return nil
}

// SetLoss sets the loss used for learning from this output head.
func (h *OutputHead) SetLoss(loss Loss) error {
	if h == nil {
		return fmt.Errorf("%w: output head is nil", ErrInvalidOutputHead)
	}
	if loss == nil {
		return fmt.Errorf("%w: output head loss is nil", ErrInvalidInput)
	}
	h.loss = loss
	return nil
}

// Loss returns the loss configured for this output head.
func (h *OutputHead) Loss() Loss {
	if h == nil {
		return nil
	}
	return h.loss
}

// WithLossWeight sets the weight applied to this output head's loss.
// A zero weight disables its contribution while retaining the objective result.
func (h *OutputHead) WithLossWeight(weight float64) error {
	if h == nil {
		return fmt.Errorf("%w: output head is nil", ErrInvalidOutputHead)
	}
	if math.IsNaN(weight) || math.IsInf(weight, 0) || weight < 0 {
		return fmt.Errorf("%w: output head loss weight must be finite and non-negative, got %v", ErrInvalidInput, weight)
	}
	h.lossWeight = weight
	return nil
}

// LossWeight returns the weight applied to this output head's loss.
func (h *OutputHead) LossWeight() float64 {
	if h == nil {
		return 0
	}
	return h.lossWeight
}

// SetTransformation configures the transformation applied to the branch output.
// Passing nil removes the transformation.
func (h *OutputHead) SetTransformation(transformation Transformation) error {
	if h == nil {
		return fmt.Errorf("%w: output head is nil", ErrInvalidOutputHead)
	}
	if transformation != nil && transformation.TypeID() == "" {
		return fmt.Errorf("%w: transformation type ID is empty", ErrInvalidOutputHead)
	}
	h.Transformation = transformation
	return nil
}

// SoftmaxTransformation reports whether this output head uses a softmax transformation.
func (h *OutputHead) SoftmaxTransformation() bool {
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

// Forward transforms the raw branch output when a transformation is configured.
func (h *OutputHead) Forward(input *Tensor, storeTrainingCache bool) (*Tensor, error) {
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
func (h *OutputHead) Backward(outputGrad *Tensor) (*Tensor, error) {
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
func (h *OutputHead) Reset() {
	if h != nil && h.Transformation != nil {
		h.Transformation.Reset()
	}
}

// Validate checks the output-head configuration.
func (h *OutputHead) Validate() error {
	if h == nil {
		return fmt.Errorf("%w: output head is nil", ErrInvalidOutputHead)
	}
	if h.Branch == nil {
		return fmt.Errorf("%w: output head branch is nil", ErrInvalidOutputHead)
	}
	if math.IsNaN(h.lossWeight) || math.IsInf(h.lossWeight, 0) || h.lossWeight < 0 {
		return fmt.Errorf("%w: output head loss weight must be finite and non-negative", ErrInvalidOutputHead)
	}
	if h.Transformation != nil && h.Transformation.TypeID() == "" {
		return fmt.Errorf("%w: output head transformation type ID is empty", ErrInvalidOutputHead)
	}
	return nil
}
