package neuraljgo

import (
	"fmt"
	"slices"
)

// Builder constructs a Network through a compact sequence of branch and layer
// configuration methods.
//
// It provides a simplified alternative to constructing networks directly
// through the Network, Branch, and Layer APIs. It uses the same underlying
// construction mechanisms and validations.
//
// The first added branch becomes the network root. Its input shape must be
// explicitly provided with WithBuilderBranchInputShape. BodyBranchID is a
// conventional identifier for the root branch, but is not mandatory.
//
// Builder derives the input shape of branch from configured predecessor branch.
// The input shape of each layer is inferred from the preceding layer or,
// for the first layer of a branch, from the branch input shape.
//
// If a layer of branch, such as a dense layer, requires a vector as input
// and the input is multidimensional a flatten layer must be added before it.
//
// At least one non-empty branch must be created before the network can be used.
//
// Build finalizes the construction process and returns the Network.
// Builder instance cannot be reused to build another network.
//
// For example:
//
//	  inputShape := neuraljgo.NewShape(28, 28)
//
//	  network, err := neuraljgo.NewBuilder().
//	    AddBranch(
//		     neuraljgo.BodyBranchID,
//		     neuraljgo.WithBuilderBranchInputShape(inputShape),
//		     neuraljgo.WithBuilderBranchOutputTransformation(neuraljgo.SoftmaxTransformation{})).
//	    AddFlattenLayer().
//	    AddDenseLayer(128, neuraljgo.ReLUActivation{}).
//	    AddDenseLayer(64, neuraljgo.ReLUActivation{}).
//	    AddDenseLayer(26, neuraljgo.LinearActivation{}).
//	    Build()
type Builder struct {
	network *Network

	branchUnderConstruction *Branch
	branchPredecessor       BranchID
	branchInputShape        Shape

	buildFinalized bool
	builderErr     error
}

// NewBuilder creates a Builder for constructing a new Network.
func NewBuilder() *Builder {
	return &Builder{
		network: NewNetwork(),
	}
}

// Build finalizes the construction process and returns the Network.
//
// It returns an error if branch registration or network validation fails.
func (b *Builder) Build() (*Network, error) {
	if err := b.builderError(); err != nil {
		return nil, err
	}

	if b.buildFinalized {
		return nil, fmt.Errorf("%w: builder has already been used", ErrBuilder)
	}

	defer func() {
		b.buildFinalized = true
	}()

	if err := b.registerBranchUnderConstruction(); err != nil {
		return nil, err
	}

	if b.network.topologyRoot == nil || len(b.network.Branches()) == 0 {
		return nil, fmt.Errorf("%w: at least one branch is required", ErrBuilder)
	}

	return b.network, nil
}

// AddBranch starts defining a new branch.
//
// Any previously constructed branch is registered in the network.
// The supplied options configure the new branch.
func (b *Builder) AddBranch(branchID BranchID, options ...BuilderBranchOption) *Builder {
	if !b.isValidBuilderState() {
		return b
	}

	if branchID == "" {
		b.setBuilderError(fmt.Errorf("%w: branch ID must not be empty", ErrBuilder))
		return b
	}

	if b.branchUnderConstruction != nil {
		// Register the previous branch.
		if err := b.registerBranchUnderConstruction(); err != nil {
			b.setBuilderError(err)
			return b
		}
	}

	b.branchUnderConstruction = NewBranch(branchID)
	b.branchPredecessor = ""
	b.branchInputShape = nil

	for _, option := range options {
		if option == nil {
			b.setBuilderError(fmt.Errorf("%w: nil option supplied for branch %s", ErrBuilder, branchID))
			return b
		}
		if err := option(b); err != nil {
			b.setBuilderError(err)
			return b
		}
	}

	return b
}

func (b *Builder) registerBranchUnderConstruction() error {
	if b.branchUnderConstruction == nil {
		return nil
	}

	var err error

	if b.branchPredecessor == "" {
		err = b.network.AddBranch(b.branchUnderConstruction)
	} else {
		err = b.network.AddBranch(b.branchUnderConstruction, WithTopologyPredecessor(b.branchPredecessor))
	}

	if err != nil {
		return fmt.Errorf("%w: registering branch %s: %w", ErrBuilder, b.branchUnderConstruction.id, err)
	}

	b.branchUnderConstruction = nil
	b.branchPredecessor = ""
	b.branchInputShape = nil

	return nil
}

type BuilderBranchOption func(b *Builder) error

// WithBuilderBranchInputShape sets the input shape of the root branch.
//
// The shape is required when constructing the first layer of the root branch.
// While if used for the successor branch the explicitly configured input shape is silently ignored.
func WithBuilderBranchInputShape(inputShape Shape) BuilderBranchOption {
	return func(b *Builder) error {
		if b.branchUnderConstruction == nil {
			return fmt.Errorf(
				"%w: cannot set branch input shape when no branch is under construction", ErrBuilder)
		}

		if err := inputShape.validateWithMaxTensorRank(); err != nil {
			return fmt.Errorf("%w: invalid shape for branch input shape: %w", ErrBuilder, err)
		}

		b.branchInputShape = inputShape.Clone()

		return nil
	}
}

// WithBuilderBranchPredecessor configures the predecessor branch.
// The predecessor must already be registered when the new branch is constructed.
func WithBuilderBranchPredecessor(predecessorID BranchID) BuilderBranchOption {
	return func(b *Builder) error {
		if b.branchUnderConstruction == nil {
			return fmt.Errorf(
				"%w: cannot set branch predecessor when no branch is under construction", ErrBuilder)
		}

		if predecessorID == "" {
			return fmt.Errorf(
				"%w: cannot set unnamed predecessor to branch %s", ErrBuilder, b.branchUnderConstruction.id)
		}

		b.branchPredecessor = predecessorID

		return nil
	}
}

// WithBuilderBranchOutputTransformation configures the branch output transformation.
// Output transformations are intended for terminal branches only.
func WithBuilderBranchOutputTransformation(transformation Transformation) BuilderBranchOption {
	return func(b *Builder) error {
		if b.branchUnderConstruction == nil {
			return fmt.Errorf(
				"%w: cannot set branch output transformation when no branch is under construction", ErrBuilder)
		}

		if transformation == nil {
			return fmt.Errorf("%w: cannot set nil output transformation to branch %s",
				ErrBuilder, b.branchUnderConstruction.id)
		}

		if err := b.branchUnderConstruction.SetOutputTransformation(transformation); err != nil {
			return fmt.Errorf("%w: cannot set output transformation to branch %s: %w",
				ErrBuilder, b.branchUnderConstruction.id, err)
		}

		return nil
	}
}

// AddDenseLayer adds a Dense layer to the branch under construction.
//
// Its input size is inferred from the preceding layer or branch,
// or explicitly configured input shape of the root branch.
//
// Dense layer requires a vector input.
func (b *Builder) AddDenseLayer(size int, activation Activation) *Builder {
	if !b.isValidBuilderState() {
		return b
	}

	if b.branchUnderConstruction == nil {
		b.setBuilderError(fmt.Errorf(
			"%w: attempted to add dense layer while no branch is under construction", ErrBuilder))
		return b
	}

	inputShape, err := b.inferLayerInputShape()
	if err != nil {
		b.setBuilderError(err)
		return b
	}

	if inputShape.Rank() != 1 {
		b.setBuilderError(fmt.Errorf(
			"%w: dense layer requires vector input, but branch %s has input shape %v: add preceding flatten layer",
			ErrBuilder, b.branchUnderConstruction.id, inputShape))
		return b
	}

	layer, err := NewDenseLayer(inputShape.Size(), size, activation)
	if err != nil {
		b.setBuilderError(fmt.Errorf(
			"%w: creating dense layer for branch %s: %w", ErrBuilder, b.branchUnderConstruction.id, err))
		return b
	}

	if err := b.branchUnderConstruction.AddLayer(layer); err != nil {
		b.setBuilderError(fmt.Errorf(
			"%w: adding dense layer to branch %s: %w", ErrBuilder, b.branchUnderConstruction.id, err))
		return b
	}

	return b
}

// AddFlattenLayer adds a Flatten layer to the branch.
//
// Its input shape is inferred from the preceding layer, branch,
// or explicitly configured input shape of the root branch.
//
// The output is a vector containing the same number of elements.
func (b *Builder) AddFlattenLayer() *Builder {
	if !b.isValidBuilderState() {
		return b
	}

	if b.branchUnderConstruction == nil {
		b.setBuilderError(fmt.Errorf(
			"%w: attempted to add flatten layer while no branch is under construction", ErrBuilder))
		return b
	}

	inputShape, err := b.inferLayerInputShape()
	if err != nil {
		b.setBuilderError(err)
		return b
	}

	layer, err := NewFlattenLayer(inputShape)
	if err != nil {
		b.setBuilderError(fmt.Errorf(
			"%w: creating flatten layer for branch %s: %w", ErrBuilder, b.branchUnderConstruction.id, err))
		return b
	}

	if err := b.branchUnderConstruction.AddLayer(layer); err != nil {
		b.setBuilderError(fmt.Errorf(
			"%w: adding flatten layer to branch %s: %w", ErrBuilder, b.branchUnderConstruction.id, err))
		return b
	}

	return b
}

// AddSoftmaxLayer adds a Softmax layer to the branch.
//
// Its input size is inferred from the preceding layer, branch,
// or explicitly configured input shape of the root branch.
//
// Softmax layer requires a vector input and produces a probability distribution
// preserving the number of elements. To produce specific number of outputs,
// configure the preceding layer with the desired output size.
// A Dense layer with linear activation is commonly used to produce the input scores.
//
// Its learning objective must use a compatible loss, such as
// CategoricalCrossEntropyLoss, but not SoftmaxCrossEntropyLoss.
//
// A final Softmax layer cannot be combined with SoftmaxTransformation.
func (b *Builder) AddSoftmaxLayer() *Builder {
	if !b.isValidBuilderState() {
		return b
	}

	if b.branchUnderConstruction == nil {
		b.setBuilderError(fmt.Errorf(
			"%w: attempted to add Softmax layer while no branch is under construction", ErrBuilder))
		return b
	}

	inputShape, err := b.inferLayerInputShape()
	if err != nil {
		b.setBuilderError(err)
		return b
	}

	if inputShape.Rank() != 1 {
		b.setBuilderError(fmt.Errorf(
			"%w: Softmax layer requires vector input, but branch %s has input shape %v: add preceding flatten layer",
			ErrBuilder, b.branchUnderConstruction.id, inputShape))
		return b
	}

	layer, err := NewSoftmaxLayer(inputShape.Size())
	if err != nil {
		b.setBuilderError(fmt.Errorf(
			"%w: creating Softmax layer for branch %s: %w", ErrBuilder, b.branchUnderConstruction.id, err))
		return b
	}

	if err := b.branchUnderConstruction.AddLayer(layer); err != nil {
		b.setBuilderError(fmt.Errorf(
			"%w: adding Softmax layer to branch %s: %w", ErrBuilder, b.branchUnderConstruction.id, err))
		return b
	}

	return b
}

// inferLayerInputShape infers the input shape of layer to be added.
func (b *Builder) inferLayerInputShape() (Shape, error) {
	if b.branchUnderConstruction == nil {
		return nil, fmt.Errorf(
			"%w: cannot infer layer input shape when no branch is under construction", ErrBuilder)
	}

	var inputShape Shape
	var err error

	// Infer from last layer
	if len(b.branchUnderConstruction.layers) > 0 {
		inputShape = b.branchUnderConstruction.layers[len(b.branchUnderConstruction.layers)-1].OutputShape()
		return inputShape, nil
	}

	// Infer from predecessor branch
	if b.branchPredecessor != "" {
		predecessor, ok := b.network.BranchByID(b.branchPredecessor)
		if !ok {
			return nil, fmt.Errorf(
				"%w: predecessor branch %s of branch %s was not found",
				ErrBuilder, b.branchPredecessor, b.branchUnderConstruction.id)
		}

		inputShape, err = predecessor.OutputShape()
		if err != nil {
			return nil, fmt.Errorf("%w: output shape of predecessor branch %s: %w", ErrBuilder, b.branchPredecessor, err)
		}

		return inputShape, nil
	}

	// Infer from user input
	if b.branchInputShape == nil {
		return nil, fmt.Errorf(
			"%w: input shape must be specified for the first layer of root branch %s",
			ErrBuilder, b.branchUnderConstruction.id)
	}

	return b.branchInputShape, nil
}

// BuildFromModel restores a Network from a ModelDTO.
//
// If model has an identity, the restored network is locked against
// operations that modify trainable parameters. Assigning a different identity
// or incrementing the model generation unlocks the network.
func (b *Builder) BuildFromModel(modelDTO *ModelDTO) (*Network, error) {
	if err := b.builderError(); err != nil {
		return nil, err
	}

	if b.buildFinalized {
		return nil, fmt.Errorf("%w: builder has already been used", ErrBuilder)
	}

	defer func() {
		b.buildFinalized = true
	}()

	network, err := buildFromModel(modelDTO)
	if err != nil {
		return nil, fmt.Errorf("%w: restoring network from model: %w", ErrBuilder, err)
	}

	if network.topologyRoot == nil || len(network.Branches()) == 0 {
		return nil, fmt.Errorf("%w: at least one branch is required", ErrBuilder)
	}

	b.network = network

	return b.network, nil
}

func buildFromModel(modelDTO *ModelDTO) (*Network, error) {
	if modelDTO == nil {
		return nil, fmt.Errorf("%w: model DTO is nil", ErrBuilder)
	}

	if modelDTO.FormatVersion != ModelFormatVersion {
		return nil, fmt.Errorf("%w: unsupported model format version %d", ErrBuilder, modelDTO.FormatVersion)
	}

	if modelDTO.Specification == nil {
		return nil, fmt.Errorf("%w: model specification is nil", ErrBuilder)
	}

	if modelDTO.Parameters == nil {
		return nil, fmt.Errorf("%w: model parameters are nil", ErrBuilder)
	}

	branchesSpecs := modelDTO.Specification.Branches
	branchesParams := modelDTO.Parameters.Branches
	if len(branchesSpecs) == 0 {
		return nil, fmt.Errorf("%w: model contains no branches", ErrBuilder)
	}

	if len(branchesSpecs) != len(branchesParams) {
		return nil, fmt.Errorf(
			"%w: model branch specifications and parameters have different lengths: %d and %d",
			ErrBuilder, len(branchesSpecs), len(branchesParams),
		)
	}

	// verify branches parameters consistency
	branchesParamsByID := make(map[BranchID]*ModelBranchParametersDTO, len(branchesParams))
	for _, branchParams := range branchesParams {
		if branchParams == nil {
			return nil, fmt.Errorf("%w: branches parameters contain nil branch", ErrBuilder)
		}

		if branchParams.ID == "" {
			return nil, fmt.Errorf("%w: branch parameters have an empty branch ID", ErrBuilder)
		}

		if _, ok := branchesParamsByID[branchParams.ID]; ok {
			return nil, fmt.Errorf("%w: branches parameters contain duplicated %s", ErrBuilder, branchParams.ID)
		}

		branchesParamsByID[branchParams.ID] = branchParams
	}

	network := NewNetwork()

	builtBranches := make([]BranchID, 0, len(branchesSpecs))

	for _, branchSpec := range branchesSpecs {
		if branchSpec == nil {
			return nil, fmt.Errorf("%w: branches specification contain nil branch", ErrBuilder)
		}

		if branchSpec.ID == "" {
			return nil, fmt.Errorf("%w: branch specification has an empty branch ID", ErrBuilder)
		}

		if slices.Contains(builtBranches, branchSpec.ID) {
			return nil, fmt.Errorf("%w: branches specification contain duplicated %s", ErrBuilder, branchSpec.ID)
		}

		branchParams, ok := branchesParamsByID[branchSpec.ID]
		if !ok {
			return nil, fmt.Errorf("%w: parameters for branch %s are missing", ErrBuilder, branchSpec.ID)
		}

		if len(branchSpec.Layers) != len(branchParams.Layers) {
			return nil, fmt.Errorf(
				"%w: layer specifications and parameters for branch %s have different lengths: %d and %d",
				ErrBuilder, branchSpec.ID, len(branchSpec.Layers), len(branchParams.Layers))
		}

		// Create branch under construction.
		branch := NewBranch(branchSpec.ID)

		// Create and append layers
		for layerIndex, layerSpec := range branchSpec.Layers {
			layerParams := branchParams.Layers[layerIndex]

			layer, err := buildLayerFromModel(layerSpec, layerParams)
			if err != nil {
				return nil, fmt.Errorf(
					"%w: branch %s, layer at index %d: %w", ErrBuilder, branchSpec.ID, layerIndex, err)
			}

			if err := branch.AddLayer(layer); err != nil {
				return nil, fmt.Errorf(
					"%w: adding layer at index %d to branch %s: %w", ErrBuilder, layerIndex, branchSpec.ID, err)
			}
		}

		// Set output transformation.
		if branchSpec.OutputTransformation.TypeID != "" {
			outputTransformation, err := buildTransformationFromModel(branchSpec.OutputTransformation)
			if err != nil {
				return nil, fmt.Errorf("%w: restoring output transformation for branch %s: %w", ErrBuilder, branchSpec.ID, err)
			}

			if err := branch.SetOutputTransformation(outputTransformation); err != nil {
				return nil, fmt.Errorf("%w: cannot restore output transformation to branch %s: %w",
					ErrBuilder, branch.id, err)
			}
		}

		// Register branch into the network.
		if branchSpec.PredecessorID == "" {
			if err := network.AddBranch(branch); err != nil {
				return nil, fmt.Errorf("%w: registering branch %s: %w", ErrBuilder, branchSpec.ID, err)
			}
		} else {
			if err := network.AddBranch(branch, WithTopologyPredecessor(branchSpec.PredecessorID)); err != nil {
				return nil, fmt.Errorf(
					"%w: registering branch %s with predecessor %s: %w", ErrBuilder, branchSpec.ID, branchSpec.PredecessorID, err)
			}
		}

		builtBranches = append(builtBranches, branchSpec.ID)
	}

	// Ensure that all parameter entries correspond to a specification.
	if len(branchesParamsByID) != len(network.Branches()) {
		return nil, fmt.Errorf("%w: restored branches mismatch: specified %d, constructed %d",
			ErrBuilder, len(branchesParamsByID), len(network.Branches()))
	}

	if modelDTO.Identity != nil {
		identity := *modelDTO.Identity
		network.SetIdentity(&identity)
		network.LockModel()
	}

	return network, nil
}

func buildLayerFromModel(layerSpec *ModelLayerSpecificationDTO, layerParams *ModelLayerParametersDTO) (Layer, error) {
	if layerSpec == nil {
		return nil, fmt.Errorf("%w: layer specification is nil", ErrBuilder)
	}

	if err := layerSpec.InputShape.validateWithMaxTensorRank(); err != nil {
		return nil, fmt.Errorf("%w: invalid input shape: %w", ErrBuilder, err)
	}

	if err := layerSpec.OutputShape.validateWithMaxTensorRank(); err != nil {
		return nil, fmt.Errorf("%w: invalid output shape: %w", ErrBuilder, err)
	}

	var layer Layer
	var err error

	switch layerSpec.TypeID {
	case DenseLayerTypeID:
		if layerSpec.Activation == nil || layerSpec.Activation.TypeID == "" {
			return nil, fmt.Errorf("%w: dense layer activation type ID is missing", ErrBuilder)
		}

		if layerSpec.Initializer == nil || layerSpec.Initializer.TypeID == "" {
			return nil, fmt.Errorf("%w: dense layer initializer type ID is missing", ErrBuilder)
		}

		activation, err := NewActivationByTypeID(layerSpec.Activation.TypeID)
		if err != nil {
			return nil, fmt.Errorf("%w: creating activation %s: %w", ErrBuilder, layerSpec.Activation.TypeID, err)
		}

		initializer, err := NewInitializerByTypeID(layerSpec.Initializer.TypeID)
		if err != nil {
			return nil, fmt.Errorf("%w: creating initializer %s: %w", ErrBuilder, layerSpec.Initializer.TypeID, err)
		}

		layer, err = NewDenseLayer(layerSpec.InputShape.Size(), layerSpec.OutputShape.Size(), activation)
		if err != nil {
			return nil, fmt.Errorf("%w: creating dense layer: %w", ErrBuilder, err)
		}

		denseLayer, ok := layer.(*DenseLayer)
		if !ok {
			return nil, fmt.Errorf(
				"%w: dense layer constructor returned unexpected type %T", ErrBuilder, layer)
		}

		denseLayer.initializer = initializer

		if layerParams == nil {
			return nil, fmt.Errorf("%w: dense layer parameters are nil", ErrBuilder)
		}

		if err := layer.restoreParameters(layerParams); err != nil {
			return nil, fmt.Errorf("%w: restoring dense layer parameters: %w", ErrBuilder, err)
		}

	case FlattenLayerTypeID:
		layer, err = NewFlattenLayer(layerSpec.InputShape)
		if err != nil {
			return nil, fmt.Errorf("%w: creating flatten layer: %w", ErrBuilder, err)
		}

	case SoftmaxLayerTypeID:
		layer, err = NewSoftmaxLayer(layerSpec.InputShape.Size())
		if err != nil {
			return nil, fmt.Errorf("%w: creating Softmax layer: %w", ErrBuilder, err)
		}

	default:
		return nil, fmt.Errorf("%w: unsupported layer type %s", ErrBuilder, layerSpec.TypeID)
	}

	if !layer.InputShape().Equal(layerSpec.InputShape) {
		return nil, fmt.Errorf(
			"%w: layer input shape mismatch: specified %v, constructed %v",
			ErrBuilder, layerSpec.InputShape, layer.InputShape())
	}

	if !layer.OutputShape().Equal(layerSpec.OutputShape) {
		return nil, fmt.Errorf(
			"%w: layer output shape mismatch: specified %v, constructed %v",
			ErrBuilder, layerSpec.OutputShape, layer.OutputShape())
	}

	return layer, nil
}

func buildTransformationFromModel(transformationDTO ModelTransformationDTO) (Transformation, error) {
	if transformationDTO.TypeID == "" {
		return nil, fmt.Errorf("%w: transformation type ID is missing", ErrBuilder)
	}

	transformation, err := NewTransformationByTypeID(transformationDTO.TypeID)
	if err != nil {
		return nil, fmt.Errorf("%w: creating transformation %s: %w", ErrBuilder, transformationDTO.TypeID, err)
	}

	if transformation == nil {
		return nil, fmt.Errorf("%w: transformation factory returned nil for type ID %s", ErrBuilder, transformationDTO.TypeID)
	}

	return transformation, nil
}

func (b *Builder) setBuilderError(err error) {
	// Preserve first error.
	if b.builderErr == nil {
		b.builderErr = err
	}
}

func (b *Builder) builderError() error {
	return b.builderErr
}

func (b *Builder) isValidBuilderState() bool {
	return b.builderErr == nil
}
