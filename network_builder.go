package neuraljgo

import "fmt"

type Builder struct {
	network    *Network
	builderErr error
}

// NewBuilder creates a Network builder with the given input shape.
// An input shape represents one input sample and excludes any batch dimension.
func NewBuilder(inputShape Shape) *Builder {
	builder := &Builder{}
	network, err := NewNetwork(inputShape)
	if err != nil {
		builder.setBuilderError(err)
		return builder
	}
	builder.network = network
	return builder
}

// Build validates the configured network, initializes its layers and returns it.
func (b *Builder) Build() (*Network, error) {
	if err := b.validateBuilderState(); err != nil {
		return nil, err
	}
	if err := b.network.Validate(); err != nil {
		return nil, fmt.Errorf("builder: %w", err)
	}
	if err := b.network.Reset(); err != nil {
		return nil, fmt.Errorf("builder: network reset: %w", err)
	}
	return b.network, nil
}

// AddInputBranch creates and registers a branch that receives the Network input.
func (b *Builder) AddInputBranch(branchID BranchID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	if err := b.network.AddInputBranch(NewBranch(branchID)); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddSuccessorBranch creates a branch and connects it to the specified predecessor.
// The current execution engine supports one predecessor per branch.
func (b *Builder) AddSuccessorBranch(branchID, predecessorID BranchID) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	predecessor, ok := b.network.Branch(predecessorID)
	if !ok {
		b.setBuilderError(fmt.Errorf("%w: predecessor branch %q does not exist", ErrInvalidBranch, predecessorID))
		return b
	}
	if err := b.network.AddSuccessorBranch(predecessor, NewBranch(branchID)); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddBranch creates a successor branch.
// Use AddInputBranch to create a branch connected directly to the Network input.
func (b *Builder) AddBranch(branchID, predecessorID BranchID) *Builder {
	return b.AddSuccessorBranch(branchID, predecessorID)
}

// AddDenseLayer appends a Dense layer to the conventional "body" input branch.
// It creates that input branch when it does not exist.
func (b *Builder) AddDenseLayer(size int, activation Activation) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	branch := b.ensureDefaultInputBranch()
	if branch == nil {
		return b
	}
	if err := b.addDenseLayer(branch, size, activation); err != nil {
		b.setBuilderError(err)
	}
	return b
}

// AddFlattenLayer appends a Flatten layer to the conventional "body" input branch.
// It creates that input branch when it does not exist.
func (b *Builder) AddFlattenLayer() *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	branch := b.ensureDefaultInputBranch()
	if branch == nil {
		return b
	}
	if err := b.addFlattenLayer(branch); err != nil {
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
// Unlike OutputTransform, this layer participates in learning and backpropagation.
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

// SetBranchOutputTransform configures the prediction-only output transform of a branch.
func (b *Builder) SetBranchOutputTransform(branchID BranchID, transform OutputTransform) *Builder {
	if !b.isValidBuilderState() {
		return b
	}
	branch, ok := b.network.Branch(branchID)
	if !ok {
		b.setBuilderError(fmt.Errorf("%w: branch %q does not exist", ErrInvalidBranch, branchID))
		return b
	}
	branch.OutputTransform = transform
	return b
}

func (b *Builder) ensureDefaultInputBranch() *Branch {
	if branch, ok := b.network.Branch(BodyBranchID); ok {
		return branch
	}
	if len(b.network.inputBranches) != 0 {
		b.setBuilderError(fmt.Errorf("%w: the default body branch does not exist; configure layers on an explicit branch", ErrInvalidBranch))
		return nil
	}
	branch := NewBranch(BodyBranchID)
	if err := b.network.AddInputBranch(branch); err != nil {
		b.setBuilderError(err)
		return nil
	}
	return branch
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
	if len(branch.Predecessors()) == 1 {
		return b.network.branchOutputShape(branch.Predecessors()[0])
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

// BuildFromModel restores a Network from the current unfinished model format.
func BuildFromModel(modelDTO *ModelDTO) (*Network, error) {
	if modelDTO == nil || modelDTO.Specification == nil || modelDTO.Parameters == nil {
		return nil, fmt.Errorf("%w: model is incomplete", ErrInvalidInput)
	}
	if modelDTO.FormatVersion != ModelFormatVersion {
		return nil, fmt.Errorf("%w: unsupported model format version %d", ErrInvalidInput, modelDTO.FormatVersion)
	}
	spec := modelDTO.Specification
	params := modelDTO.Parameters
	if len(spec.Branches) == 0 {
		return nil, fmt.Errorf("%w: model has no branch specifications", ErrInvalidInput)
	}
	if len(params.Branches) != len(spec.Branches) {
		return nil, fmt.Errorf("%w: branch specification and parameter counts differ", ErrInvalidInput)
	}

	network, err := NewNetwork(spec.InputShape)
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
		branchesByID[branchSpec.ID] = NewBranch(branchSpec.ID)
	}

	// Connect root branches first. Remaining branches are attached in dependency
	// order so input specifications need not be serialized in topological order.
	connected := make(map[BranchID]struct{}, len(spec.Branches))
	for _, branchSpec := range spec.Branches {
		if len(branchSpec.PredecessorIDs) == 0 {
			if err := network.AddInputBranch(branchesByID[branchSpec.ID]); err != nil {
				return nil, err
			}
			connected[branchSpec.ID] = struct{}{}
		}
	}

	for len(connected) < len(branchesByID) {
		progress := false
		for _, branchSpec := range spec.Branches {
			if _, exists := connected[branchSpec.ID]; exists {
				continue
			}
			if len(branchSpec.PredecessorIDs) != 1 {
				// TODO(dag): Multiple predecessor reconstruction requires the
				// merge operation and execution support, which are not implemented.
				return nil, fmt.Errorf("%w: branch %q has %d predecessors; multiple-predecessor models are not supported",
					ErrInvalidBranch, branchSpec.ID, len(branchSpec.PredecessorIDs))
			}
			predecessor, exists := branchesByID[branchSpec.PredecessorIDs[0]]
			if !exists {
				return nil, fmt.Errorf("%w: predecessor branch %q of branch %q does not exist",
					ErrInvalidBranch, branchSpec.PredecessorIDs[0], branchSpec.ID)
			}
			if _, predecessorConnected := connected[predecessor.ID]; !predecessorConnected {
				continue
			}
			if err := network.AddSuccessorBranch(predecessor, branchesByID[branchSpec.ID]); err != nil {
				return nil, err
			}
			connected[branchSpec.ID] = struct{}{}
			progress = true
		}
		if !progress {
			return nil, fmt.Errorf("%w: branch topology contains a cycle or disconnected branches", ErrInvalidNetwork)
		}
	}

	for _, branchSpec := range spec.Branches {
		branch := branchesByID[branchSpec.ID]
		if branchSpec.OutputTransform != "" {
			transform, err := NewOutputTransformByTypeID(branchSpec.OutputTransform)
			if err != nil {
				return nil, err
			}
			branch.OutputTransform = transform
		}

		branchParams, exists := params.Branches[branchSpec.ID]
		if !exists {
			return nil, fmt.Errorf("%w: parameters for branch %q are missing", ErrInvalidInput, branchSpec.ID)
		}
		if len(branchSpec.Layers) != len(branchParams) {
			return nil, fmt.Errorf("%w: layer specification and parameter counts differ for branch %q",
				ErrInvalidInput, branchSpec.ID)
		}
		for layerIndex, layerSpec := range branchSpec.Layers {
			layer, err := buildLayerFromDTO(layerSpec, branchParams[layerIndex])
			if err != nil {
				return nil, fmt.Errorf("builder: branch %q layer %d: %w", branchSpec.ID, layerIndex, err)
			}
			branch.Layers = append(branch.Layers, layer)
		}
	}

	if err := network.Validate(); err != nil {
		return nil, fmt.Errorf("builder: restored model: %w", err)
	}
	if modelDTO.Identity != nil {
		network.SetIdentity(modelDTO.Identity)
		network.LockModel()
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
