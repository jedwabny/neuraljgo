package neuraljgo

// LearningObjective configures one supervised training objective for an output branch.
// Intermediate branches cannot be selected directly; they receive gradients from
// successor branches through backpropagation.
type LearningObjective struct {
	OutputBranchID BranchID
	Target         *Tensor
	Loss           Loss
	LossWeight     float64
}

// NewLearningObjective creates a learning objective for an output branch.
// A loss weight of 1 gives the objective its full contribution to the total loss.
func NewLearningObjective(outputBranchID BranchID, target *Tensor, loss Loss) LearningObjective {
	return LearningObjective{
		OutputBranchID: outputBranchID,
		Target:         target,
		Loss:           loss,
		LossWeight:     1,
	}
}

// WithLossWeight sets the contribution of the objective to the total loss and gradient.
// A weight of zero evaluates and reports the loss without updating parameters from it.
func (o LearningObjective) WithLossWeight(weight float64) LearningObjective {
	o.LossWeight = weight
	return o
}

// LearningResult contains loss values produced before the learning update.
type LearningResult struct {
	// Losses contains the unweighted loss calculated for each selected output branch.
	Losses map[BranchID]float64

	// TotalLoss is the sum of the selected losses multiplied by their weights.
	TotalLoss float64
}
