package neuraljgo

// LearningObjective supplies a target for one configured output head.
// The loss function and its weight are configured on OutputHead.
type LearningObjective struct {
	OutputHeadID OutputHeadID
	Target       *Tensor
}

// NewLearningObjective creates a learning objective for an output head.
func NewLearningObjective(outputHeadID OutputHeadID, target *Tensor) LearningObjective {
	return LearningObjective{
		OutputHeadID: outputHeadID,
		Target:       target,
	}
}

// LearningResult contains predictions and loss values produced before
// the learning update.
type LearningResult struct {
	// Predictions contains predictions from all configured output heads.
	Predictions map[OutputHeadID]*Tensor

	// OutputHeadLosses contains the loss calculated for each selected output head.
	OutputHeadLosses map[OutputHeadID]float64

	// TotalLoss is the weighted sum of the selected output-head losses.
	TotalLoss float64
}
