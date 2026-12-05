package neuraljgo

import (
	"fmt"
	"math"
)

type Network struct {
	identity      *IdentityDTO
	inputShape    Shape
	inputBranches []*Branch
	modelLocked   bool
}

// NewNetwork creates a network with the given input shape and no branches.
// Use AddInputBranch to register one or more branches that receive the network input.
func NewNetwork(inputShape Shape) (*Network, error) {
	if inputShape == nil {
		return nil, fmt.Errorf("%w: network input shape is nil", ErrInvalidInput)
	}
	if err := inputShape.validateWithMaxTensorRank(); err != nil {
		return nil, fmt.Errorf("%w: network input shape: %v", ErrInvalidInput, err)
	}
	return &Network{inputShape: inputShape.Clone()}, nil
}

// InputShape returns a copy of the network input shape.
func (n *Network) InputShape() Shape {
	if n == nil {
		return nil
	}
	return n.inputShape.Clone()
}

// Reset reinitializes trainable parameters and clears training caches.
// It returns ErrModelLocked when the network is locked.
func (n *Network) Reset() error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	if n.modelLocked {
		return ErrModelLocked
	}
	if err := n.Validate(); err != nil {
		return err
	}
	n.clearTrainingCaches()
	for _, branch := range n.orderedBranches() {
		if err := branch.Reset(); err != nil {
			return err
		}
	}
	return nil
}

func (n *Network) clearTrainingCaches() {
	if n == nil {
		return
	}
	for _, branch := range n.orderedBranches() {
		branch.ClearTrainingCache()
	}
}

// Predict evaluates the network and returns predictions for all output branches.
//
// An output branch is a terminal branch: it has no successors. Intermediate
// branch outputs are used internally and are not returned by Predict.
// OutputTransform is applied only to output branches and is not part of Learn's
// differentiable computation.
func (n *Network) Predict(input *Tensor) (map[BranchID]*Tensor, error) {
	branchOutputs, err := n.forward(input, false)
	if err != nil {
		return nil, err
	}
	return n.predictions(branchOutputs)
}

func (n *Network) predictions(branchOutputs map[*Branch]*Tensor) (map[BranchID]*Tensor, error) {
	outputBranches := n.OutputBranches()
	predictions := make(map[BranchID]*Tensor, len(outputBranches))
	for _, branch := range outputBranches {
		output := branchOutputs[branch]
		if output == nil {
			return nil, fmt.Errorf("%w: output for branch %q is unavailable", ErrInvalidNetwork, branch.ID)
		}
		if branch.OutputTransform != nil {
			var err error
			output, err = branch.OutputTransform.Apply(output.Clone())
			if err != nil {
				return nil, fmt.Errorf("network predict: output transform for branch %q: %w", branch.ID, err)
			}
			if output == nil {
				return nil, fmt.Errorf("%w: output transform for branch %q returned nil", ErrInvalidNetwork, branch.ID)
			}
		} else {
			output = output.Clone()
		}
		predictions[branch.ID] = output
	}
	return predictions, nil
}

// forward evaluates branches in topological order and returns every raw branch output.
// Output transforms are deliberately excluded: they are prediction-only operations.
func (n *Network) forward(input *Tensor, storeTrainingCache bool) (map[*Branch]*Tensor, error) {
	if n == nil {
		return nil, fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	n.clearTrainingCaches()
	succeeded := false
	defer func() {
		if !succeeded {
			n.clearTrainingCaches()
		}
	}()

	if input == nil {
		return nil, fmt.Errorf("%w: network input tensor is nil", ErrInvalidInput)
	}
	if !input.Shape().Equal(n.inputShape) {
		return nil, fmt.Errorf("%w: network input shape mismatch: expected %v, got %v",
			ErrInvalidInput, n.inputShape, input.Shape())
	}
	if err := n.Validate(); err != nil {
		return nil, err
	}

	ordered := n.orderedBranches()
	branchOutputs := make(map[*Branch]*Tensor, len(ordered))
	for _, branch := range ordered {
		var branchInput *Tensor
		switch len(branch.predecessors) {
		case 0:
			branchInput = input.Clone()
		case 1:
			predecessor := branch.predecessors[0]
			predecessorOutput, ok := branchOutputs[predecessor]
			if !ok {
				return nil, fmt.Errorf("%w: output of predecessor branch %q is unavailable",
					ErrInvalidNetwork, predecessor.ID)
			}
			branchInput = predecessorOutput.Clone()
		default:
			// TODO(dag): The public topology uses plural Predecessors, but forward
			// execution currently supports exactly one predecessor. Supporting
			// multiple predecessors requires a merge operation and input-shape contract.
			return nil, fmt.Errorf("%w: branch %q has %d predecessors; multiple-predecessor execution is not implemented",
				ErrInvalidNetwork, branch.ID, len(branch.predecessors))
		}

		output := branchInput
		for layerIndex, layer := range branch.Layers {
			var err error
			output, err = layer.Forward(output, storeTrainingCache)
			if err != nil {
				return nil, fmt.Errorf("network forward: branch %q layer %d: %w", branch.ID, layerIndex, err)
			}
			if output == nil {
				return nil, fmt.Errorf("%w: branch %q layer %d returned a nil output",
					ErrInvalidNetwork, branch.ID, layerIndex)
			}
		}
		branchOutputs[branch] = output
	}

	succeeded = true
	return branchOutputs, nil
}

// Learn evaluates the network, computes the selected output-branch objectives,
// back-propagates their combined gradients through intermediate branches, and
// updates the participating parameters.
//
// Learning objectives can target only output branches (branches without
// successors). Intermediate branches receive gradients from their successors
// automatically and do not have independently configurable losses or weights.
// Losses are calculated from raw branch outputs; OutputTransform is prediction-only.
func (n *Network) Learn(input *Tensor, optimizer Optimizer, objectives ...LearningObjective) (*LearningResult, error) {
	if n == nil {
		return nil, fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	if n.modelLocked {
		return nil, ErrModelLocked
	}
	if len(objectives) == 0 {
		return nil, fmt.Errorf("%w: at least one learning objective is required", ErrInvalidInput)
	}
	if optimizer == nil {
		return nil, fmt.Errorf("%w: optimizer is nil", ErrInvalidInput)
	}

	n.clearTrainingCaches()
	succeeded := false
	defer func() {
		if !succeeded {
			n.clearTrainingCaches()
		}
	}()
	if input == nil {
		return nil, fmt.Errorf("%w: network input tensor is nil", ErrInvalidInput)
	}
	if !input.Shape().Equal(n.inputShape) {
		return nil, fmt.Errorf("%w: network input shape mismatch: expected %v, got %v",
			ErrInvalidInput, n.inputShape, input.Shape())
	}
	if err := n.Validate(); err != nil {
		return nil, err
	}

	outputBranches := make(map[BranchID]*Branch, len(n.OutputBranches()))
	for _, branch := range n.OutputBranches() {
		outputBranches[branch.ID] = branch
	}
	selectedBranches := make(map[BranchID]*Branch, len(objectives))
	for _, objective := range objectives {
		if objective.OutputBranchID == "" {
			return nil, fmt.Errorf("%w: learning objective has an empty output branch ID", ErrInvalidInput)
		}
		if objective.Target == nil {
			return nil, fmt.Errorf("%w: target for output branch %q is nil", ErrInvalidInput, objective.OutputBranchID)
		}
		if objective.Loss == nil {
			return nil, fmt.Errorf("%w: loss for output branch %q is nil", ErrInvalidInput, objective.OutputBranchID)
		}
		if math.IsNaN(objective.LossWeight) || math.IsInf(objective.LossWeight, 0) || objective.LossWeight < 0 {
			return nil, fmt.Errorf("%w: loss weight for output branch %q must be finite and non-negative",
				ErrInvalidInput, objective.OutputBranchID)
		}
		branch, exists := outputBranches[objective.OutputBranchID]
		if !exists {
			return nil, fmt.Errorf("%w: branch %q is not an output branch",
				ErrInvalidBranch, objective.OutputBranchID)
		}
		if _, duplicate := selectedBranches[objective.OutputBranchID]; duplicate {
			return nil, fmt.Errorf("%w: duplicate learning objective for output branch %q",
				ErrInvalidInput, objective.OutputBranchID)
		}
		switch objective.Loss.(type) {
		case SoftmaxCrossEntropyLoss, *SoftmaxCrossEntropyLoss:
			if hasFinalSoftmaxLayer(branch) {
				return nil, fmt.Errorf("network learn: SoftmaxCrossEntropyLoss expects logits, but branch %q ends with an ordinary Softmax layer",
					branch.ID)
			}
		case CrossEntropyLoss, *CrossEntropyLoss:
			if isSoftmaxOutputTransform(branch.OutputTransform) {
				return nil, fmt.Errorf("network learn: CrossEntropyLoss operates on raw branch outputs; use SoftmaxCrossEntropyLoss when Softmax is only an OutputTransform")
			}
		}
		selectedBranches[objective.OutputBranchID] = branch
	}

	branchOutputs, err := n.forward(input, true)
	if err != nil {
		return nil, err
	}
	branchLosses := make(map[BranchID]float64, len(objectives))
	totalLoss := 0.0
	branchGradients := make(map[*Branch]*Tensor, len(objectives))

	// Each objective contributes a gradient at its output branch's raw output.
	for _, objective := range objectives {
		branch := selectedBranches[objective.OutputBranchID]
		rawOutput := branchOutputs[branch]
		lossValue, err := objective.Loss.Forward(rawOutput, objective.Target)
		if err != nil {
			return nil, fmt.Errorf("network learn: loss for output branch %q: %w", branch.ID, err)
		}
		branchLosses[branch.ID] = lossValue
		totalLoss += objective.LossWeight * lossValue
		if objective.LossWeight == 0 {
			continue
		}
		lossGradient, err := objective.Loss.Gradient(rawOutput, objective.Target)
		if err != nil {
			return nil, fmt.Errorf("network learn: gradient for output branch %q: %w", branch.ID, err)
		}
		if objective.LossWeight != 1 {
			lossGradient = lossGradient.MulScalar(objective.LossWeight)
		}
		if err := accumulateGradient(branchGradients, branch, lossGradient); err != nil {
			return nil, fmt.Errorf("network learn: accumulating gradient for branch %q: %w", branch.ID, err)
		}
	}

	// Reverse topological traversal accumulates successor gradients into predecessors.
	ordered := n.orderedBranches()
	for branchIndex := len(ordered) - 1; branchIndex >= 0; branchIndex-- {
		branch := ordered[branchIndex]
		gradient, hasGradient := branchGradients[branch]
		if !hasGradient {
			continue
		}
		for layerIndex := len(branch.Layers) - 1; layerIndex >= 0; layerIndex-- {
			gradient, err = branch.Layers[layerIndex].Backward(gradient)
			if err != nil {
				return nil, fmt.Errorf("network learn: branch %q layer %d backward: %w",
					branch.ID, layerIndex, err)
			}
		}
		if len(branch.predecessors) == 1 {
			predecessor := branch.predecessors[0]
			if err := accumulateGradient(branchGradients, predecessor, gradient); err != nil {
				return nil, fmt.Errorf("network learn: accumulating gradient for predecessor branch %q: %w",
					predecessor.ID, err)
			}
		}
	}

	// Apply gradients only to branches that participate in the selected objectives.
	for _, branch := range ordered {
		if _, hasGradient := branchGradients[branch]; !hasGradient {
			continue
		}
		for layerIndex, layer := range branch.Layers {
			if err := layer.ApplyGradients(optimizer); err != nil {
				return nil, fmt.Errorf("network learn: applying gradients for branch %q layer %d: %w",
					branch.ID, layerIndex, err)
			}
		}
	}

	succeeded = true
	return &LearningResult{Losses: branchLosses, TotalLoss: totalLoss}, nil
}

func hasFinalSoftmaxLayer(branch *Branch) bool {
	if branch == nil || len(branch.Layers) == 0 {
		return false
	}
	_, ok := branch.Layers[len(branch.Layers)-1].(*SoftmaxLayer)
	return ok
}

func isSoftmaxOutputTransform(transform OutputTransform) bool {
	switch transform.(type) {
	case SoftmaxOutputTransform, *SoftmaxOutputTransform:
		return true
	default:
		return false
	}
}

func accumulateGradient(gradients map[*Branch]*Tensor, branch *Branch, gradient *Tensor) error {
	if branch == nil {
		return fmt.Errorf("%w: cannot accumulate gradient for a nil branch", ErrInvalidBranch)
	}
	if gradient == nil {
		return fmt.Errorf("%w: gradient is nil", ErrInvalidInput)
	}
	current, exists := gradients[branch]
	if !exists {
		gradients[branch] = gradient.Clone()
		return nil
	}
	combined, err := current.Add(gradient)
	if err != nil {
		return err
	}
	gradients[branch] = combined
	return nil
}

// ModelDTO returns the network architecture and parameters in the current unfinished format version 1.
func (n *Network) ModelDTO() *ModelDTO {
	if n == nil {
		return nil
	}
	ordered := n.orderedBranches()
	model := &ModelDTO{
		FormatVersion: ModelFormatVersion,
		Identity:      cloneIdentity(n.identity),
		Specification: &SpecificationDTO{
			InputShape: n.inputShape.Clone(),
			Branches:   make([]*BranchSpecificationDTO, 0, len(ordered)),
		},
		Parameters: &ParametersDTO{
			Branches: make(map[BranchID][]*LayerParametersDTO, len(ordered)),
		},
	}
	for _, branch := range ordered {
		branchSpec := &BranchSpecificationDTO{
			ID:             branch.ID,
			PredecessorIDs: make([]BranchID, 0, len(branch.predecessors)),
			Layers:         make([]*LayerSpecificationDTO, 0, len(branch.Layers)),
		}
		for _, predecessor := range branch.predecessors {
			branchSpec.PredecessorIDs = append(branchSpec.PredecessorIDs, predecessor.ID)
		}
		if branch.OutputTransform != nil {
			branchSpec.OutputTransform = branch.OutputTransform.TypeID()
		}
		layerParameters := make([]*LayerParametersDTO, 0, len(branch.Layers))
		for _, layer := range branch.Layers {
			branchSpec.Layers = append(branchSpec.Layers, layer.Specification())
			layerParameters = append(layerParameters, layer.Parameters())
		}
		model.Specification.Branches = append(model.Specification.Branches, branchSpec)
		model.Parameters.Branches[branch.ID] = layerParameters
	}
	return model
}
