package neuraljgo

import (
	"fmt"
	"slices"
)

// BranchID uniquely identifies a branch within a Network.
type BranchID string

// Predefined branch identifiers used for creating and addressing network branches.
// They do not impose any configuration on the corresponding branch and has no special meaning to Network, which treats all branches uniformly.
//
// The predefined values cover the most common use cases and are intended as convenient starting points.
// The set can be extended in user code.
//
// BodyBranchID is a conventional identifier for a branch that serves
// as the network input branch or is the only branch in a model.
const (
	BodyBranchID           BranchID = "body"
	OutputBranchID         BranchID = "output"
	PolicyBranchID         BranchID = "policy"
	ValueBranchID          BranchID = "value"
	ClassificationBranchID BranchID = "classification"
	RegressionBranchID     BranchID = "regression"
)

// Branch is a sequential processing path within a Network.
// It receives input from its predecessor or directly from the network input
// when it is a root branch. Its successors consume the branch output.
//
// Non-root branches extend their predecessors processing paths
// and can produce distinct network outputs.
type Branch struct {
	id BranchID

	// Topology relationships. Managed exclusively by the Network API
	// to maintain consistency between predecessors and successors.
	predecessor *Branch
	successors  []*Branch

	// The sequential processing layers of the branch.
	layers []Layer

	// Indicates whether the branch has been registered within a Network.
	// Registered branches cannot be structurally modified.
	// This field must be set and checked by Network.
	registered bool

	// outputTransformation post-processes the raw output of branch to produce its prediction.
	// It should be applied only when the branch is a network output (i.e. terminal branch).
	// It does not participate in backpropagation.
	//
	// Use an ordinary Layer when the operation must be part of the branch
	// sequential computation and participate in backpropagation.
	outputTransformation Transformation
}

// NewBranch creates a detached branch with the given ID and options.
// Add layers and register the branch with a Network to include it in the network topology.
func NewBranch(id BranchID, options ...BranchOption) *Branch {
	branch := &Branch{
		id:         id,
		successors: make([]*Branch, 0, 1),
		layers:     make([]Layer, 0, 5),
	}

	for _, option := range options {
		option(branch)
	}

	return branch
}

// BranchOption configures a branch during construction.
type BranchOption func(*Branch)

// WithBranchOutputTransformation configures the output transformation applied to the branch.
func WithBranchOutputTransformation(transformation Transformation) BranchOption {
	return func(b *Branch) {
		b.outputTransformation = transformation
	}
}

// WithSoftmaxOutputTransformation configures a Softmax transformation for the branch output.
func WithBranchSoftmaxOutputTransformation() BranchOption {
	return func(b *Branch) {
		b.outputTransformation = SoftmaxTransformation{}
	}
}

// SetOutputTransformation configures the output transformation applied to the branch.
// It returns an error if branch is already registered within a Network.
func (b *Branch) SetOutputTransformation(transformation Transformation) error {
	if b.registered {
		return fmt.Errorf("%w: cannot modify output transformation of registered branch %s",
			ErrInvalidBranch, b.id)
	}

	b.outputTransformation = transformation

	return nil
}

// SoftmaxTransformation reports whether this Branch uses a Softmax output transformation.
func (b *Branch) SoftmaxOutputTransformation() bool {
	switch b.outputTransformation.(type) {
	case SoftmaxTransformation, *SoftmaxTransformation:
		return true
	default:
		return false
	}
}

// AddLayer appends a layer to the branch processing sequence.
//
// The input shape of the added layer must match the output shape
// of the preceding layer. The first layer defines the branch input shape.
//
// It returns an error if the layer input shape does not match the preceding
// layer output shape, or the branch is already registered within a Network.
func (b *Branch) AddLayer(layer Layer) error {
	if layer == nil {
		return fmt.Errorf("%w: cannot add nil layer to branch %s", ErrInvalidBranch, b.id)
	}

	if b.registered {
		return fmt.Errorf("%w: cannot add layer to registered branch %s", ErrInvalidBranch, b.id)
	}

	if len(b.layers) > 0 {
		previousShape := b.layers[len(b.layers)-1].OutputShape()
		inputShape := layer.InputShape()

		if !previousShape.Equal(inputShape) {
			return fmt.Errorf(
				"%w: cannot add layer to branch %s: input shape %v does not match previous layer output shape %v",
				ErrInvalidLayer, b.id, inputShape, previousShape,
			)
		}
	}

	b.layers = append(b.layers, layer)

	return nil
}

// ID returns the unique identifier of the branch.
func (b *Branch) ID() BranchID {
	return b.id
}

// Predecessor returns the predecessor branch.
// It returns nil if the branch is the root of the network topology.
func (b *Branch) Predecessor() *Branch {
	return b.predecessor
}

// Successors returns a shallow copy of the branch direct successors.
// Modifying the returned slice does not modify the branch topology.
func (b *Branch) Successors() []*Branch {
	return slices.Clone(b.successors)
}

// Layers returns a shallow copy of the branch layers.
// Modifying the returned slice does not modify the branch layers sequence.
// The returned elements reference the original Layer instances.
func (b *Branch) Layers() []Layer {
	return slices.Clone(b.layers)
}

// InputShape returns the shape of tensors accepted by the branch.
// It is inferred from the first layer input.
// It returns an error if the branch has no layers.
func (b *Branch) InputShape() (Shape, error) {
	if len(b.layers) == 0 {
		return nil, fmt.Errorf("%w: branch %s has zero layers", ErrInvalidBranch, b.id)
	}
	return b.layers[0].InputShape().Clone(), nil
}

// OutputShape returns the shape of tensors produced by the branch.
// It is inferred from the last layer output.
// It returns an error if the branch has no layers.
func (b *Branch) OutputShape() (Shape, error) {
	if len(b.layers) == 0 {
		return nil, fmt.Errorf("%w: branch %s has zero layers", ErrInvalidBranch, b.id)
	}
	return b.layers[len(b.layers)-1].OutputShape().Clone(), nil
}

// clearTrainingCache removes data retained by every layer in the branch
// for backward propagation without changing layer parameters.
func (b *Branch) clearTrainingCache() {
	for _, layer := range b.layers {
		if layer != nil {
			layer.clearTrainingCache()
		}
	}
}

// reset reinitializes trainable parameters and clears training caches in every layer in this branch.
func (b *Branch) reset() error {
	for layerIndex, layer := range b.layers {
		if layer == nil {
			continue
		}
		if err := layer.reset(); err != nil {
			return fmt.Errorf("branch %s layer %d reset: %w", b.id, layerIndex, err)
		}
	}
	return nil
}
