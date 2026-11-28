package neuraljgo

import (
	"fmt"
)

type Builder struct {
	network    *Network
	builderErr error
}

// NewBuilder creates a Network builder with the given signature and input shape.
//
// An input shape represents one input sample and excludes any batch dimension.
// A new builder starts with an empty body branch. Output heads are optional.
func NewBuilder(signature string, inputShape Shape) *Builder {
	builder := &Builder{}
	network, err := NewNetwork(signature, inputShape)
	if err != nil {
		builder.setBuilderError(err)
		return builder
	}
	builder.network = network
	return builder
}

// Build validates the configured network, initializes its layers and returns it.
// A network may contain only a body branch and no output heads.
func (b *Builder) Build() (*Network, error) {
	if err := b.validateBuilderState(); err != nil {
		return nil, err
	}
	if err := b.network.Validate(); err != nil {
		return nil, fmt.Errorf("builder: %w", err)
	}

	// Layer.Reset initializes trainable parameters as well as clearing layer caches.
	b.network.Reset()
	return b.network, nil
}

// AddDenseLayer appends a Dense layer to the body branch.
func (b *Builder) AddDenseLayer(size int, activation Activation) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	if len(b.network.Branches) != 1 {
		b.setBuilderError(fmt.Errorf("builder: body layers must be configured before adding child branches"))
		return b
	}
	if err := b.addDenseLayer(b.network.Body, size, activation); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddFlattenLayer appends a Flatten layer to the body branch.
func (b *Builder) AddFlattenLayer() *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	if len(b.network.Branches) != 1 {
		b.setBuilderError(fmt.Errorf("builder: body layers must be configured before adding child branches"))
		return b
	}
	if err := b.addFlattenLayer(b.network.Body); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddBranch creates a branch whose input comes from the specified parent branch.
// Use BodyBranchID to create a branch directly from the network body.
func (b *Builder) AddBranch(branchID BranchID, parentID BranchID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	parent, ok := b.network.Branch(parentID)
	if !ok {
		b.setBuilderError(fmt.Errorf("%w: parent branch %q does not exist", ErrInvalidBranch, parentID))
		return b
	}
	if err := b.network.AddBranch(NewBranch(branchID, parent)); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddBranchDenseLayer appends a Dense layer to the specified branch.
func (b *Builder) AddBranchDenseLayer(branchID BranchID, size int, activation Activation) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	branch, ok := b.network.Branch(branchID)
	if !ok {
		b.setBuilderError(fmt.Errorf("%w: branch %q does not exist", ErrInvalidBranch, branchID))
		return b
	}
	if err := b.addDenseLayer(branch, size, activation); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddBranchFlattenLayer appends a Flatten layer to the specified branch.
func (b *Builder) AddBranchFlattenLayer(branchID BranchID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	branch, ok := b.network.Branch(branchID)
	if !ok {
		b.setBuilderError(fmt.Errorf("%w: branch %q does not exist", ErrInvalidBranch, branchID))
		return b
	}
	if err := b.addFlattenLayer(branch); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddBranchSoftmaxLayer appends an ordinary Softmax layer to the specified branch.
// Unlike an output-head transformation, this layer is part of the branch itself.
func (b *Builder) AddBranchSoftmaxLayer(branchID BranchID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	branch, ok := b.network.Branch(branchID)
	if !ok {
		b.setBuilderError(fmt.Errorf("%w: branch %q does not exist", ErrInvalidBranch, branchID))
		return b
	}
	inputShape := b.branchInputShape(branch)
	if inputShape.Rank() != 1 {
		b.setBuilderError(fmt.Errorf("%w: Softmax layer requires a vector input, got shape %v", ErrInvalidBranch, inputShape))
		return b
	}
	layer, err := NewSoftmaxLayer(inputShape.Size())
	if err != nil {
		b.setBuilderError(err)
		return b
	}
	branch.Layers = append(branch.Layers, layer)
	return b
}

// AddOutputHead associates an output head with an existing branch.
func (b *Builder) AddOutputHead(headID HeadID, branchID BranchID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	branch, ok := b.network.Branch(branchID)
	if !ok {
		b.setBuilderError(fmt.Errorf("%w: branch %q does not exist", ErrInvalidBranch, branchID))
		return b
	}
	if err := b.network.AddOutputHead(headID, branch); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddHead creates a child branch of the body and associates an output head with it.
// It is retained as a convenience for the common body-plus-head architecture.
func (b *Builder) AddHead(headID HeadID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	branchID := BranchID("head/" + string(headID))
	if _, exists := b.network.Branch(branchID); exists {
		b.setBuilderError(fmt.Errorf("%w: branch %q already exists", ErrInvalidBranch, branchID))
		return b
	}
	if err := b.network.AddBranch(NewBranch(branchID, b.network.Body)); err != nil {
		b.setBuilderError(err)
		return b
	}
	if err := b.network.AddOutputHead(headID, b.network.Branches[len(b.network.Branches)-1]); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddHeadDenseLayer appends a Dense layer to the branch associated with headID.
func (b *Builder) AddHeadDenseLayer(headID HeadID, size int, activation Activation) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	head, ok := b.network.OutputHeads[headID]
	if !ok || head == nil {
		b.setBuilderError(fmt.Errorf("%w: output head %q does not exist", ErrInvalidOutputHead, headID))
		return b
	}
	if err := b.addDenseLayer(head.Branch, size, activation); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddHeadSoftmaxLayer appends an ordinary Softmax layer to the branch associated with headID.
func (b *Builder) AddHeadSoftmaxLayer(headID HeadID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	head, ok := b.network.OutputHeads[headID]
	if !ok || head == nil {
		b.setBuilderError(fmt.Errorf("%w: output head %q does not exist", ErrInvalidOutputHead, headID))
		return b
	}
	return b.AddBranchSoftmaxLayer(head.Branch.ID)
}

// WithHeadSoftmaxTransformation configures the output-head-only Softmax transformation.
// The transformation is not an ordinary branch layer.
func (b *Builder) WithHeadSoftmaxTransformation(headID HeadID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	head, ok := b.network.OutputHeads[headID]
	if !ok || head == nil {
		b.setBuilderError(fmt.Errorf("%w: output head %q does not exist", ErrInvalidOutputHead, headID))
		return b
	}
	head.SetTransformation(NewSoftmaxTransformation())
	return b
}

// WithHeadLoss configures the default loss for an output head.
// A LearningObjective can override this loss for an individual learning operation.
func (b *Builder) WithHeadLoss(headID HeadID, loss Loss) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	head, ok := b.network.OutputHeads[headID]
	if !ok || head == nil {
		b.setBuilderError(fmt.Errorf("%w: output head %q does not exist", ErrInvalidOutputHead, headID))
		return b
	}
	if loss == nil {
		b.setBuilderError(fmt.Errorf("%w: loss for output head %q is nil", ErrInvalidInput, headID))
		return b
	}
	head.SetLoss(loss)
	return b
}

func (b *Builder) addDenseLayer(branch *Branch, size int, activation Activation) error {
	inputShape := b.branchInputShape(branch)
	if inputShape.Rank() != 1 {
		return fmt.Errorf("%w: Dense layer requires a vector input, got shape %v", ErrInvalidBranch, inputShape)
	}
	layer, err := NewDenseLayer(inputShape.Size(), size, activation)
	if err != nil {
		return err
	}
	branch.Layers = append(branch.Layers, layer)
	return nil
}

func (b *Builder) addFlattenLayer(branch *Branch) error {
	inputShape := b.branchInputShape(branch)
	layer, err := NewFlattenLayer(inputShape)
	if err != nil {
		return err
	}
	branch.Layers = append(branch.Layers, layer)
	return nil
}

func (b *Builder) branchInputShape(branch *Branch) Shape {
	if len(branch.Layers) > 0 {
		return branch.Layers[len(branch.Layers)-1].OutputShape()
	}
	if branch.Parent != nil {
		return b.network.branchOutputShape(branch.Parent)
	}
	return b.network.inputShape.Clone()
}

func (b *Builder) setBuilderError(err error) {
	if b.builderErr == nil {
		b.builderErr = err
	}
}

func (b *Builder) validateBuilderState() error {
	return b.builderErr
}

func (b *Builder) isValidBuilderState() bool {
	return b != nil && b.network != nil && b.validateBuilderState() == nil
}

// BuildFromModel restores a Network from model format version 1 or 2.
func BuildFromModel(modelDTO *ModelDTO) (*Network, error) {
	if modelDTO == nil || modelDTO.Metadata == nil || modelDTO.Specification == nil || modelDTO.Parameters == nil {
		return nil, fmt.Errorf("%w: model is incomplete", ErrInvalidInput)
	}

	switch modelDTO.FormatVersion {
	case 1:
		return buildFromModelV1(modelDTO)
	case CurrentModelFormatVersion:
		return buildFromModelV2(modelDTO)
	default:
		return nil, fmt.Errorf("%w: unsupported model format version %d", ErrInvalidInput, modelDTO.FormatVersion)
	}
}

func buildFromModelV1(modelDTO *ModelDTO) (*Network, error) {
	spec := modelDTO.Specification
	params := modelDTO.Parameters
	if len(spec.BodyLayers) != len(params.BodyLayers) {
		return nil, fmt.Errorf("%w: model body layer specification and parameter counts differ", ErrInvalidInput)
	}

	network, err := NewNetwork(modelDTO.Metadata.Signature, spec.InputShape)
	if err != nil {
		return nil, err
	}

	for index, layerSpec := range spec.BodyLayers {
		layer, err := buildLayerFromDTO(layerSpec, params.BodyLayers[index])
		if err != nil {
			return nil, fmt.Errorf("builder: body layer %d: %w", index, err)
		}
		network.Body.Layers = append(network.Body.Layers, layer)
	}

	for headID, headSpec := range spec.OutputHeads {
		if headSpec == nil {
			return nil, fmt.Errorf("%w: output head %q has no specification", ErrInvalidInput, headID)
		}
		headParams, exists := params.OutputHeads[headID]
		if !exists || headParams == nil {
			return nil, fmt.Errorf("%w: output head %q has no parameters", ErrInvalidInput, headID)
		}
		if len(headSpec.HeadLayers) != len(headParams.HeadLayers) {
			return nil, fmt.Errorf("%w: layer specification and parameter counts differ for output head %q", ErrInvalidInput, headID)
		}

		branchID := BranchID("head/" + string(headID))
		branch := NewBranch(branchID, network.Body)
		if err := network.AddBranch(branch); err != nil {
			return nil, err
		}
		for index, layerSpec := range headSpec.HeadLayers {
			layer, err := buildLayerFromDTO(layerSpec, headParams.HeadLayers[index])
			if err != nil {
				return nil, fmt.Errorf("builder: output head %q layer %d: %w", headID, index, err)
			}
			branch.Layers = append(branch.Layers, layer)
		}

		if err := network.AddOutputHead(headID, branch); err != nil {
			return nil, err
		}
		if headSpec.SoftmaxTransformation {
			network.OutputHeads[headID].SetTransformation(NewSoftmaxTransformation())
		}
	}

	if err := network.Validate(); err != nil {
		return nil, fmt.Errorf("builder: restored version 1 model: %w", err)
	}
	return network, nil
}

func buildFromModelV2(modelDTO *ModelDTO) (*Network, error) {
	spec := modelDTO.Specification
	params := modelDTO.Parameters
	if len(spec.Branches) == 0 {
		return nil, fmt.Errorf("%w: model has no branch specifications", ErrInvalidInput)
	}
	if len(params.Branches) != len(spec.Branches) {
		return nil, fmt.Errorf("%w: branch specification and parameter counts differ", ErrInvalidInput)
	}

	network, err := NewNetwork(modelDTO.Metadata.Signature, spec.InputShape)
	if err != nil {
		return nil, err
	}

	branchesByID := make(map[BranchID]*Branch, len(spec.Branches))
	for index, branchSpec := range spec.Branches {
		if branchSpec == nil {
			return nil, fmt.Errorf("%w: branch specification at index %d is nil", ErrInvalidInput, index)
		}
		if branchSpec.ID == "" {
			return nil, fmt.Errorf("%w: branch specification at index %d has an empty ID", ErrInvalidInput, index)
		}
		if _, exists := branchesByID[branchSpec.ID]; exists {
			return nil, fmt.Errorf("%w: duplicate branch ID %q in model", ErrInvalidInput, branchSpec.ID)
		}

		var branch *Branch
		if branchSpec.ID == BodyBranchID {
			branch = network.Body
		} else {
			branch = NewBranch(branchSpec.ID, nil)
		}
		branchesByID[branchSpec.ID] = branch
	}
	bodyFound := false
	for _, branchSpec := range spec.Branches {
		if branchSpec.ID == BodyBranchID {
			if branchSpec.ParentID != nil {
				return nil, fmt.Errorf("%w: body branch must not have a parent", ErrInvalidInput)
			}
			bodyFound = true
			continue
		}
		if branchSpec.ParentID == nil {
			return nil, fmt.Errorf("%w: non-body branch %q has no parent ID", ErrInvalidInput, branchSpec.ID)
		}
		parent, exists := branchesByID[*branchSpec.ParentID]
		if !exists {
			return nil, fmt.Errorf("%w: parent branch %q of branch %q does not exist", ErrInvalidInput, *branchSpec.ParentID, branchSpec.ID)
		}
		branchesByID[branchSpec.ID].Parent = parent
	}
	if !bodyFound {
		return nil, fmt.Errorf("%w: model does not define the body branch", ErrInvalidInput)
	}

	network.Branches = make([]*Branch, 0, len(spec.Branches))
	for _, branchSpec := range spec.Branches {
		branch := branchesByID[branchSpec.ID]
		network.Branches = append(network.Branches, branch)

		branchParams, exists := params.Branches[branchSpec.ID]
		if !exists {
			return nil, fmt.Errorf("%w: parameters for branch %q are missing", ErrInvalidInput, branchSpec.ID)
		}
		if len(branchSpec.Layers) != len(branchParams) {
			return nil, fmt.Errorf("%w: layer specification and parameter counts differ for branch %q", ErrInvalidInput, branchSpec.ID)
		}
		for layerIndex, layerSpec := range branchSpec.Layers {
			layer, err := buildLayerFromDTO(layerSpec, branchParams[layerIndex])
			if err != nil {
				return nil, fmt.Errorf("builder: branch %q layer %d: %w", branchSpec.ID, layerIndex, err)
			}
			branch.Layers = append(branch.Layers, layer)
		}
	}

	for headID, headSpec := range spec.OutputHeads {
		if headSpec == nil {
			return nil, fmt.Errorf("%w: output head %q has no specification", ErrInvalidInput, headID)
		}
		branch, exists := branchesByID[headSpec.BranchID]
		if !exists {
			return nil, fmt.Errorf("%w: output head %q references unknown branch %q", ErrInvalidInput, headID, headSpec.BranchID)
		}
		if err := network.AddOutputHead(headID, branch); err != nil {
			return nil, err
		}
		if headSpec.LossTypeID != "" {
			loss, err := NewLossByTypeID(headSpec.LossTypeID)
			if err != nil {
				return nil, err
			}
			network.OutputHeads[headID].SetLoss(loss)
		}
		if headSpec.Transformation != "" {
			transformation, err := NewTransformationByTypeID(headSpec.Transformation)
			if err != nil {
				return nil, err
			}
			network.OutputHeads[headID].SetTransformation(transformation)
		}
	}

	if err := network.Validate(); err != nil {
		return nil, fmt.Errorf("builder: restored version 2 model: %w", err)
	}
	return network, nil
}

func buildLayerFromDTO(spec *LayerSpecificationDTO, params *LayerParametersDTO) (Layer, error) {
	if spec == nil {
		return nil, fmt.Errorf("%w: layer specification is nil", ErrInvalidInput)
	}
	if params == nil {
		return nil, fmt.Errorf("%w: layer parameters are nil", ErrInvalidInput)
	}

	var layer Layer
	var err error
	switch spec.TypeID {
	case DenseLayerTypeID:
		if spec.Activation == nil || spec.Activation.TypeID == "" {
			return nil, fmt.Errorf("%w: Dense layer activation type ID is missing", ErrInvalidInput)
		}
		activation, err := NewActivationByTypeID(spec.Activation.TypeID)
		if err != nil {
			return nil, err
		}
		layer, err = NewDenseLayer(spec.InputShape.Size(), spec.OutputShape.Size(), activation)
	case FlattenLayerTypeID:
		layer, err = NewFlattenLayer(spec.InputShape)
	case SoftmaxLayerTypeID:
		layer, err = NewSoftmaxLayer(spec.InputShape.Size())
	default:
		return nil, fmt.Errorf("%w: unsupported layer type ID %q", ErrInvalidInput, spec.TypeID)
	}
	if err != nil {
		return nil, err
	}
	if err := layer.RestoreParameters(params); err != nil {
		return nil, err
	}
	return layer, nil
}
