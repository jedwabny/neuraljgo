package neuraljgo

import (
	"fmt"
)

type Network struct {
	signature  string
	inputShape Shape

	// Body is the root branch. It is also included in Branches.
	Body *Branch

	// Branches contains every branch in the network, including Body.
	// Parent relationships define the topology; slice order is not significant.
	Branches []*Branch

	// OutputHeads contains optional outputs associated with branches.
	OutputHeads map[HeadID]*Head
}

// NewNetwork creates a headless Network with an empty body branch.
//
// Additional branches and output heads are optional and can be added directly
// to the returned Network or constructed with Builder.
func NewNetwork(signature string, inputShape Shape) (*Network, error) {
	if inputShape == nil {
		return nil, fmt.Errorf("%w: network input shape is nil", ErrInvalidInput)
	}
	if err := inputShape.validateWithMaxTensorRank(); err != nil {
		return nil, fmt.Errorf("%w: network input shape: %v", ErrInvalidInput, err)
	}

	body := NewBranch(BodyBranchID, nil)
	network := &Network{
		signature:   signature,
		inputShape:  inputShape.Clone(),
		Body:        body,
		Branches:    []*Branch{body},
		OutputHeads: make(map[HeadID]*Head),
	}
	return network, nil
}

// Signature returns the network signature.
func (n *Network) Signature() string {
	if n == nil {
		return ""
	}
	return n.signature
}

// InputShape returns a copy of the network input shape.
func (n *Network) InputShape() Shape {
	if n == nil {
		return nil
	}
	return n.inputShape.Clone()
}

// Reset resets all branch layers and output-head transformations.
// Layer.Reset may also reinitialize trainable parameters.
func (n *Network) Reset() {
	if n == nil {
		return
	}
	for _, branch := range n.Branches {
		branch.Reset()
	}
	for _, head := range n.OutputHeads {
		head.Reset()
	}
}

func (n *Network) clearTrainingCaches() {
	if n == nil {
		return
	}

	seen := make(map[*Branch]struct{}, len(n.Branches)+1)
	if n.Body != nil {
		n.Body.ClearTrainingCache()
		seen[n.Body] = struct{}{}
	}
	for _, branch := range n.Branches {
		if branch == nil {
			continue
		}
		if _, exists := seen[branch]; exists {
			continue
		}
		branch.ClearTrainingCache()
		seen[branch] = struct{}{}
	}
	for _, head := range n.OutputHeads {
		head.Reset()
	}
}

// Predict evaluates the network and returns predictions for all configured output heads.
func (n *Network) Predict(input *Tensor) (map[HeadID]*Tensor, error) {
	predictions, _, err := n.forward(input, false)
	return predictions, err
}

// forward evaluates branches in parent-before-child order.
// The second result contains each branch's raw output, before any output-head transformation.
func (n *Network) forward(input *Tensor, storeTrainingCache bool) (map[HeadID]*Tensor, map[*Branch]*Tensor, error) {
	if n == nil {
		return nil, nil, fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}

	n.clearTrainingCaches()
	succeeded := false
	defer func() {
		if !succeeded {
			n.clearTrainingCaches()
		}
	}()

	if input == nil {
		return nil, nil, fmt.Errorf("%w: network input tensor is nil", ErrInvalidInput)
	}
	if !input.Shape().Equal(n.inputShape) {
		return nil, nil, fmt.Errorf(
			"%w: network input shape mismatch: expected %v, got %v",
			ErrInvalidInput, n.inputShape, input.Shape(),
		)
	}
	if err := n.Validate(); err != nil {
		return nil, nil, err
	}

	ordered := n.orderedBranches()
	headByBranch := make(map[*Branch]struct {
		id   HeadID
		head *Head
	}, len(n.OutputHeads))
	for headID, head := range n.OutputHeads {
		headByBranch[head.Branch] = struct {
			id   HeadID
			head *Head
		}{id: headID, head: head}
	}

	branchOutputs := make(map[*Branch]*Tensor, len(ordered))
	predictions := make(map[HeadID]*Tensor, len(n.OutputHeads))

	for _, branch := range ordered {
		var branchInput *Tensor
		if branch.Parent == nil {
			branchInput = input.Clone()
		} else {
			parentOutput, ok := branchOutputs[branch.Parent]
			if !ok {
				return nil, nil, fmt.Errorf("%w: output of parent branch %q is unavailable", ErrInvalidNetwork, branch.Parent.ID)
			}
			branchInput = parentOutput.Clone()
		}

		output := branchInput
		for layerIndex, layer := range branch.Layers {
			var err error
			output, err = layer.Forward(output, storeTrainingCache)
			if err != nil {
				return nil, nil, fmt.Errorf("network forward: branch %q layer %d: %w", branch.ID, layerIndex, err)
			}
			if output == nil {
				return nil, nil, fmt.Errorf("%w: branch %q layer %d returned a nil output", ErrInvalidNetwork, branch.ID, layerIndex)
			}
		}

		branchOutputs[branch] = output

		if outputHead, exists := headByBranch[branch]; exists {
			prediction, err := outputHead.head.Forward(output, storeTrainingCache)
			if err != nil {
				return nil, nil, fmt.Errorf("network forward: output head %q: %w", outputHead.id, err)
			}
			predictions[outputHead.id] = prediction
		}
	}

	succeeded = true
	return predictions, branchOutputs, nil
}

// Learn evaluates the network, computes selected output-head objectives,
// back-propagates their combined gradients through the branch tree, and updates parameters.
//
// Only heads present in objectives participate in learning. A head-specific default
// loss is used when the corresponding objective does not supply a Loss.
func (n *Network) Learn(input *Tensor, objectives LearningObjectives, optimizer Optimizer) (*LearningResult, error) {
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
	if err := n.Validate(); err != nil {
		return nil, err
	}
	if len(objectives) > 0 && optimizer == nil {
		return nil, fmt.Errorf("%w: optimizer is nil", ErrInvalidInput)
	}

	// Validate all learning objectives before running forward propagation.
	losses := make(map[HeadID]Loss, len(objectives))
	for headID, objective := range objectives {
		head, exists := n.OutputHeads[headID]
		if !exists || head == nil {
			return nil, fmt.Errorf("%w: no output head with ID %q", ErrInvalidOutputHead, headID)
		}
		if objective.Target == nil {
			return nil, fmt.Errorf("%w: target for output head %q is nil", ErrInvalidInput, headID)
		}

		loss := objective.Loss
		if loss == nil {
			loss = head.Loss()
		}
		if loss == nil {
			return nil, fmt.Errorf("%w: no loss configured for output head %q", ErrInvalidOutputHead, headID)
		}
		losses[headID] = loss

		_, usesSoftmaxCrossEntropy := loss.(SoftmaxCrossEntropyLoss)
		if head.SoftmaxTransformation() && !usesSoftmaxCrossEntropy {
			return nil, fmt.Errorf(
				"network learn: output head %q uses softmax transformation; SoftmaxCrossEntropyLoss is required",
				headID,
			)
		}
		if usesSoftmaxCrossEntropy && head.Transformation != nil && !head.SoftmaxTransformation() {
			return nil, fmt.Errorf(
				"network learn: SoftmaxCrossEntropyLoss requires raw logits or a softmax output transformation",
			)
		}
		if usesSoftmaxCrossEntropy && len(head.Branch.Layers) > 0 {
			if _, isSoftmaxLayer := head.Branch.Layers[len(head.Branch.Layers)-1].(*SoftmaxLayer); isSoftmaxLayer {
				return nil, fmt.Errorf(
					"network learn: SoftmaxCrossEntropyLoss is invalid when Softmax is the final ordinary branch layer; use CrossEntropyLoss",
				)
			}
		}
	}

	predictions, branchOutputs, err := n.forward(input, true)
	if err != nil {
		return nil, err
	}

	headLosses := make(map[HeadID]float64, len(objectives))
	totalLoss := 0.0
	branchGradients := make(map[*Branch]*Tensor, len(objectives))

	// Each selected output head contributes a gradient at its branch output.
	for headID, objective := range objectives {
		head := n.OutputHeads[headID]
		loss := losses[headID]

		lossInput := predictions[headID]
		_, usesSoftmaxCrossEntropy := loss.(SoftmaxCrossEntropyLoss)
		if usesSoftmaxCrossEntropy {
			lossInput = branchOutputs[head.Branch]
		}

		lossValue, err := loss.Forward(lossInput, objective.Target)
		if err != nil {
			return nil, fmt.Errorf("network learn: loss for output head %q: %w", headID, err)
		}
		headLosses[headID] = lossValue
		totalLoss += objective.Weight * lossValue

		lossGradient, err := loss.Gradient(lossInput, objective.Target)
		if err != nil {
			return nil, fmt.Errorf("network learn: gradient for output head %q: %w", headID, err)
		}
		if objective.Weight != 1 {
			lossGradient = lossGradient.MulScalar(objective.Weight)
		}

		var branchGradient *Tensor
		if usesSoftmaxCrossEntropy && head.SoftmaxTransformation() {
			// This loss already returns the gradient with respect to raw logits.
			branchGradient = lossGradient
		} else {
			branchGradient, err = head.Backward(lossGradient)
			if err != nil {
				return nil, fmt.Errorf("network learn: output head %q backward: %w", headID, err)
			}
		}

		if err := accumulateGradient(branchGradients, head.Branch, branchGradient); err != nil {
			return nil, fmt.Errorf("network learn: output head %q gradient: %w", headID, err)
		}
	}

	// Reverse traversal accumulates gradients from child branches into their parents.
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
				return nil, fmt.Errorf(
					"network learn: branch %q layer %d backward: %w",
					branch.ID, layerIndex, err,
				)
			}
		}

		if branch.Parent != nil {
			if err := accumulateGradient(branchGradients, branch.Parent, gradient); err != nil {
				return nil, fmt.Errorf("network learn: accumulating gradient for parent branch %q: %w", branch.Parent.ID, err)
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
				return nil, fmt.Errorf(
					"network learn: applying gradients for branch %q layer %d: %w",
					branch.ID, layerIndex, err,
				)
			}
		}
	}

	succeeded = true
	return &LearningResult{
		Predictions: predictions,
		HeadsLoss:   headLosses,
		TotalLoss:   totalLoss,
	}, nil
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

// ModelDTO returns the current network architecture and parameters in model format version 2.
func (n *Network) ModelDTO() *ModelDTO {
	if n == nil {
		return nil
	}

	model := &ModelDTO{
		FormatVersion: CurrentModelFormatVersion,
		Metadata: &MetadataDTO{
			Signature: n.signature,
		},
		Specification: &SpecificationDTO{
			InputShape:  n.inputShape.Clone(),
			Branches:    make([]*BranchSpecificationDTO, 0, len(n.Branches)),
			OutputHeads: make(map[HeadID]*OutputHeadSpecificationDTO, len(n.OutputHeads)),
		},
		Parameters: &ParametersDTO{
			Branches: make(map[BranchID][]*LayerParametersDTO, len(n.Branches)),
		},
	}

	for _, branch := range n.Branches {
		if branch == nil {
			continue
		}
		branchSpec := &BranchSpecificationDTO{
			ID:     branch.ID,
			Layers: make([]*LayerSpecificationDTO, 0, len(branch.Layers)),
		}
		if branch.Parent != nil {
			parentID := branch.Parent.ID
			branchSpec.ParentID = &parentID
		}

		layerParameters := make([]*LayerParametersDTO, 0, len(branch.Layers))
		for _, layer := range branch.Layers {
			branchSpec.Layers = append(branchSpec.Layers, layer.Specification())
			layerParameters = append(layerParameters, layer.Parameters())
		}
		model.Specification.Branches = append(model.Specification.Branches, branchSpec)
		model.Parameters.Branches[branch.ID] = layerParameters
	}

	for headID, head := range n.OutputHeads {
		if head == nil || head.Branch == nil {
			continue
		}
		headSpec := &OutputHeadSpecificationDTO{
			BranchID: head.Branch.ID,
		}
		if head.Transformation != nil {
			headSpec.Transformation = head.Transformation.TypeID()
		}
		if loss, ok := head.loss.(LossWithTypeID); ok {
			headSpec.LossTypeID = loss.TypeID()
		}
		model.Specification.OutputHeads[headID] = headSpec
	}

	return model
}
