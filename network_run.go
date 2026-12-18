package neuraljgo

import (
	"fmt"
	"math"
	"slices"
)

// Predict performs a forward pass for the given input
// and returns the predictions for all terminal branches.
//
// Output transformations are applied to terminal branches, if configured.
func (n *Network) Predict(input *Tensor) (map[BranchID]*Tensor, error) {
	return n.processBranches(input, true, false)
}

// processBranches processes all branches in the network topology
// and returns the outputs of terminal branches.
//
// Depending on withOutputTransformation, it returns raw outputs
// or applies terminal branches output transformations.
// If withTrainingCache is true, layers retain the data required for backpropagation.
// These options are mutually exclusive, although both may be false.
//
// If processing fails during cache-storing execution,
// all training caches in the network are cleared.
func (n *Network) processBranches(input *Tensor, withOutputTransformation bool, withTrainingCache bool) (map[BranchID]*Tensor, error) {
	if withOutputTransformation && withTrainingCache {
		return nil, fmt.Errorf(
			"%w: network process: training cache storage and output transformations cannot both be enabled",
			ErrProcessing)
	}

	succeeded := false

	if withTrainingCache {
		n.clearTrainingCache()

		defer func() {
			if !succeeded {
				n.clearTrainingCache()
			}
		}()
	}

	if input == nil {
		return nil, fmt.Errorf("%w: network forward: input tensor is nil", ErrInvalidInput)
	}
	if n.topologyRoot == nil {
		return nil, fmt.Errorf("%w: network forward: topology root is nil", ErrInvalidNetwork)
	}

	branches := n.Branches()

	intermediateOutputs := make(map[*Branch]*Tensor, len(branches))
	terminalOutputs := make(map[BranchID]*Tensor)

	for _, branch := range branches {
		if err := validateBranchConformance(branch); err != nil {
			return nil, fmt.Errorf(
				"%w: network forward: branch %s: %w", ErrInvalidBranch, branch.id, err,
			)
		}

		var branchInput *Tensor

		if branch == n.topologyRoot {
			branchInput = input
		} else {
			var exists bool
			branchInput, exists = intermediateOutputs[branch.predecessor]
			if !exists {
				return nil, fmt.Errorf(
					"%w: network forward: output of predecessor for branch %s is unavailable", ErrProcessing, branch.id,
				)
			}
		}

		var branchOutput *Tensor
		var err error

		switch {
		case withTrainingCache:
			branchOutput, err = branch.forwardWithTrainingCache(branchInput)
		case withOutputTransformation && len(branch.successors) == 0:
			branchOutput, err = branch.Predict(branchInput)
		default:
			branchOutput, err = branch.Forward(branchInput)
		}

		if err != nil {
			return nil, fmt.Errorf("%w: network forward: branch %s: %w", ErrProcessing, branch.id, err)
		}

		// Branch without successors is a terminal branch
		if len(branch.successors) == 0 {
			terminalOutputs[branch.id] = branchOutput
		} else {
			intermediateOutputs[branch] = branchOutput
		}
	}

	succeeded = true

	return terminalOutputs, nil
}

// Learn performs one supervised learning step.
//
// It evaluates the network, calculates the selected learning objectives,
// backpropagates their combined gradients through the branch topology,
// and updates the participating trainable parameters.
//
// Learning objectives can target only terminal branches.
// Intermediate branches receive gradients from their successors.
//
// Loss values are calculated using raw branch outputs.
// Output transformations are not part of the learning computation.
//
// Individual loss values are reported without weighting.
// LossWeight scales their contribution to TotalLoss and the gradients.
//
// It returns the loss values calculated before parameter updates.
func (n *Network) Learn(input *Tensor, optimizer Optimizer, objectives ...LearningObjective) (*LearningResult, error) {
	if n.modelLocked {
		return nil, ErrModelLocked
	}

	if n.topologyRoot == nil {
		return nil, fmt.Errorf("%w: network learn: topology root is nil", ErrInvalidNetwork)
	}

	if input == nil {
		return nil, fmt.Errorf("%w: network learn: input tensor is nil", ErrInvalidInput)
	}

	if optimizer == nil {
		return nil, fmt.Errorf("%w: network learn: optimizer is nil", ErrInvalidInput)
	}

	if len(objectives) == 0 {
		return nil, fmt.Errorf("%w: network learn: at least one learning objective is required", ErrInvalidInput)
	}

	// Validate objectives.
	objectivesBranches := make(map[BranchID]*Branch, len(objectives))

	for _, objective := range objectives {
		branch, ok := n.BranchByID(objective.BranchID)
		if !ok {
			return nil, fmt.Errorf("%w: branch by ID %s not found", ErrLearningObjective, objective.BranchID)
		}

		if _, ok := objectivesBranches[objective.BranchID]; ok {
			return nil, fmt.Errorf("%w: duplicate learning objective for branch %s", ErrLearningObjective, objective.BranchID)
		}

		if err := objective.validate(branch); err != nil {
			return nil, fmt.Errorf("%w: objective for branch %s: %w", ErrLearningObjective, objective.BranchID, err)
		}

		objectivesBranches[objective.BranchID] = branch
	}

	// Raw, unnormalized terminal outputs.
	terminalOutputs, err := n.processBranches(input, false, true)
	if err != nil {
		return nil, err
	}

	defer n.clearTrainingCache()

	losses := make(map[BranchID]float64, len(objectives))
	totalLoss := 0.0

	// Gradients with respect to the raw output of the corresponding branch.
	networkGrads := make(map[BranchID]*Tensor, len(objectives))

	// Evaluate objectives and collect their output gradients.
	for _, objective := range objectives {
		branch := objectivesBranches[objective.BranchID]

		rawOutput, ok := terminalOutputs[objective.BranchID]
		if !ok {
			return nil, fmt.Errorf("%w: branch %s not found in forward pass results",
				ErrLearningObjective, objective.BranchID)
		}

		lossValue, lossGrad, err := objective.evaluate(branch, rawOutput)
		if err != nil {
			return nil, fmt.Errorf("network learn: objective for branch %s: %w", branch.id, err)
		}

		losses[branch.id] = lossValue
		totalLoss += objective.LossWeight * lossValue

		if math.IsNaN(totalLoss) || math.IsInf(totalLoss, 0) {
			return nil, fmt.Errorf("%w: network learn: total loss is not finite", ErrProcessing)
		}

		// A zero-weight objective does not contribute to parameter updates.
		if lossGrad == nil {
			continue
		}

		if err := accumulateBranchGradient(networkGrads, branch, lossGrad); err != nil {
			return nil, fmt.Errorf("network learn: accumulating gradient for branch %s: %w", branch.id, err)
		}
	}

	// Backpropagation in reverse topological order.
	allNetworkBranches := n.Branches()

	for _, branch := range slices.Backward(allNetworkBranches) {
		outputGrad, ok := networkGrads[branch.id]
		if !ok {
			continue
		}

		inputGrad, err := branch.backward(outputGrad)
		if err != nil {
			return nil, fmt.Errorf("network learn: branch %s backward: %w", branch.id, err)
		}

		if inputGrad == nil {
			return nil, fmt.Errorf("%w: network learn: branch %s returned a nil input gradient", ErrProcessing, branch.id)
		}

		// The root branch has no predecessor to propagate gradient.
		if branch.predecessor == nil {
			continue
		}

		if err := accumulateBranchGradient(networkGrads, branch.predecessor, inputGrad); err != nil {
			return nil, fmt.Errorf(
				"network learn: accumulating gradient for predecessor branch %s: %w",
				branch.predecessor.id, err,
			)
		}
	}

	// Apply gradients after backward operations completed successfully.
	for _, branch := range allNetworkBranches {
		if _, ok := networkGrads[branch.id]; !ok {
			continue
		}

		if err := branch.applyGradients(optimizer); err != nil {
			return nil, fmt.Errorf("network learn: branch %s apply gradients: %w", branch.id, err)
		}
	}

	return &LearningResult{
		Losses:    losses,
		TotalLoss: totalLoss,
	}, nil
}

func accumulateBranchGradient(networkGrads map[BranchID]*Tensor, branch *Branch, branchGrad *Tensor) error {
	if branch == nil {
		return fmt.Errorf("%w: accumulate branch %s gradient: branch is nil", ErrInvalidBranch, branch.id)
	}

	if branchGrad == nil {
		return fmt.Errorf("%w: accumulate branch %s gradient: gradient is nil", ErrInvalidGradient, branch.id)
	}

	storedGrad, ok := networkGrads[branch.id]
	if !ok {
		branchOutputShape := branch.layers[len(branch.layers)-1].OutputShape()
		if !branchGrad.Shape().Equal(branchOutputShape) {
			return fmt.Errorf(
				"%w: accumulate branch %s gradient: gradient shape mismatch: expected %v, got %v",
				ErrInvalidGradient, branch.id, branchOutputShape, branchGrad.Shape(),
			)
		}
		networkGrads[branch.id] = branchGrad.Clone()
		return nil
	}

	accumulatedGrad, err := storedGrad.Add(branchGrad)
	if err != nil {
		return fmt.Errorf("%w: accumulate branch %s gradient: %w", ErrProcessing, branch.id, err)
	}

	networkGrads[branch.id] = accumulatedGrad

	return nil
}
