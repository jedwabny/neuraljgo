package neuraljgo

import (
	"fmt"
	"math"
)

// LearningObjective configures one supervised training objective for a terminal branch.
//
// Intermediate branches cannot be selected.
// They receive gradients from their successors through backpropagation.
type LearningObjective struct {
	BranchID BranchID

	// Target contains the expected output for the branch.
	Target *Tensor

	// Loss calculates the objective value and its gradient.
	Loss Loss

	// LossWeight scales this objective contribution to the combined learning objective and gradient.
	//
	// A weight of 1 gives the objective its full contribution.
	// A weight of 0 evaluates and reports the loss without contributing a gradient.
	LossWeight float64
}

// NewLearningObjective creates a learning objective for an output branch.
func NewLearningObjective(branchID BranchID, target *Tensor, loss Loss, lossWeight float64) LearningObjective {
	return LearningObjective{
		BranchID:   branchID,
		Target:     target,
		Loss:       loss,
		LossWeight: lossWeight,
	}
}

// LearningResult contains loss values produced by learning operation before trainable parameters are updated.
type LearningResult struct {
	// Losses contains the unweighted loss calculated for each selected output branch.
	Losses map[BranchID]float64

	// TotalLoss is the sum of the selected losses multiplied by their weights.
	TotalLoss float64
}

// evaluate calculates the objective loss and its weighted output gradient.
//
// rawOutput must be the untransformed output produced by the branch final layer
// during the corresponding forward pass.
//
// The returned loss value is unweighted. The returned gradient includes
// LossWeight and is nil when LossWeight is zero.
func (o LearningObjective) evaluate(branch *Branch, rawOutput *Tensor) (float64, *Tensor, error) {
	if err := o.validate(branch); err != nil {
		return 0, nil, err
	}

	if rawOutput == nil {
		return 0, nil, fmt.Errorf(
			"%w: raw output for branch %s is nil", ErrInvalidInput, branch.id,
		)
	}

	expectedShape := branch.layers[len(branch.layers)-1].OutputShape()
	if !rawOutput.Shape().Equal(expectedShape) {
		return 0, nil, fmt.Errorf(
			"%w: raw output shape mismatch for branch %s: expected %v, got %v",
			ErrInvalidInput, branch.id, expectedShape, rawOutput.Shape(),
		)
	}

	lossValue, err := o.Loss.Forward(rawOutput, o.Target)
	if err != nil {
		return 0, nil, fmt.Errorf(
			"learning objective for branch %s: calculate loss: %w", branch.id, err,
		)
	}

	if math.IsNaN(lossValue) || math.IsInf(lossValue, 0) {
		return 0, nil, fmt.Errorf(
			"%w: loss for branch %s returned a non-finite value", ErrProcessing, branch.id,
		)
	}

	// Gradient cannot contribute to parameter updates.
	if o.LossWeight == 0 {
		return lossValue, nil, nil
	}

	gradient, err := o.Loss.Gradient(rawOutput, o.Target)
	if err != nil {
		return 0, nil, fmt.Errorf(
			"learning objective for branch %s: calculate gradient: %w", branch.id, err,
		)
	}

	if gradient == nil {
		return 0, nil, fmt.Errorf(
			"%w: loss for branch %s returned a nil gradient", ErrProcessing, branch.id,
		)
	}

	if !gradient.Shape().Equal(rawOutput.Shape()) {
		return 0, nil, fmt.Errorf(
			"%w: loss gradient shape mismatch for branch %s: expected %v, got %v",
			ErrProcessing, branch.id, rawOutput.Shape(), gradient.Shape(),
		)
	}

	if gradient.DataSize() != gradient.Size() {
		return 0, nil, fmt.Errorf(
			"%w: loss gradient data size for branch %s does not match its tensor size",
			ErrProcessing, branch.id,
		)
	}

	if o.LossWeight != 1 {
		gradient = gradient.MulScalar(o.LossWeight)
	}

	return lossValue, gradient, nil
}

// Validate verifies that the objective is correctly configured
// and compatible with the given registered terminal branch.
//
// Losses are checked against the type of the branch final layer.
// Output transformations are not part of the training path.

// Loss compatibility is determined by the raw output of the branch final layer,
// because output transformations are not applied during training.
//
// Output transformations must remain compatible with the selected loss.
// In particular, SoftmaxTransformation requires SoftmaxCrossEntropyLoss,
// which applies softmax internally during training.
func (l LearningObjective) validate(branch *Branch) error {
	if branch == nil {
		return fmt.Errorf("%w: learning objective branch is nil", ErrInvalidBranch)
	}

	if !branch.registered {
		return fmt.Errorf("%w: learning objective branch %s is not registered in a network", ErrInvalidBranch, branch.id)
	}

	if l.BranchID == "" {
		return fmt.Errorf("%w: learning objective has an empty branch ID", ErrInvalidInput)
	}

	if l.BranchID != branch.id {
		return fmt.Errorf("%w: learning objective branch ID %s does not match branch ID %s", ErrInvalidInput, l.BranchID, branch.id)
	}

	if len(branch.successors) != 0 {
		return fmt.Errorf("%w: branch %s is not terminal and cannot have a learning objective", ErrInvalidBranch, branch.id)
	}

	if len(branch.layers) == 0 {
		return fmt.Errorf("%w: branch %s has zero layers", ErrInvalidBranch, branch.id)
	}

	if l.Target == nil {
		return fmt.Errorf("%w: target for branch %s is nil", ErrInvalidInput, branch.id)
	}

	if l.Loss == nil {
		return fmt.Errorf("%w: loss for branch %s is nil", ErrInvalidInput, branch.id)
	}

	if math.IsNaN(l.LossWeight) || math.IsInf(l.LossWeight, 0) || l.LossWeight < 0 {
		return fmt.Errorf("%w: loss weight for branch %s must be finite and non-negative", ErrInvalidInput, branch.id)
	}

	lastLayer := branch.layers[len(branch.layers)-1]

	// The target must have the same shape as the raw output produced by the final layer.
	lastLayerShape := lastLayer.OutputShape()
	if !l.Target.Shape().Equal(lastLayerShape) {
		return fmt.Errorf(
			"%w: target shape mismatch for branch %s: expected %v, got %v",
			ErrInvalidInput, branch.id, lastLayerShape, l.Target.Shape(),
		)
	}

	// Applying Softmax transformation after Softmax layer would apply softmax twice.
	if isSoftmaxLayer(lastLayer) && branch.SoftmaxOutputTransformation() {
		return fmt.Errorf(
			"%w: branch %s has both a final Softmax layer and a Softmax output transformation",
			ErrInvalidBranch, branch.id,
		)
	}

	if branch.SoftmaxOutputTransformation() {
		switch l.Loss.(type) {
		case SoftmaxCrossEntropyLoss, *SoftmaxCrossEntropyLoss:
			// Compatible.
		default:
			return fmt.Errorf(
				"%w: branch %s uses a Softmax output transformation, which requires SoftmaxCrossEntropyLoss",
				ErrInvalidInput, branch.id,
			)
		}
	}

	// Validate compatibility of the losses.
	switch l.Loss.(type) {
	case SoftmaxCrossEntropyLoss, *SoftmaxCrossEntropyLoss:
		if isSoftmaxLayer(lastLayer) {
			return fmt.Errorf(
				"%w: SoftmaxCrossEntropyLoss expects raw scores, but branch %s ends with an ordinary Softmax layer",
				ErrInvalidInput, branch.id,
			)
		}

	case CategoricalCrossEntropyLoss, *CategoricalCrossEntropyLoss:
		if !isSoftmaxLayer(lastLayer) {
			return fmt.Errorf(
				"%w: CategoricalCrossEntropyLoss expects categorical probabilities, but branch %s does not end with an ordinary Softmax layer",
				ErrInvalidInput, branch.id,
			)
		}
	}

	return nil
}
