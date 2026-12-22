package neuraljgo

import "fmt"

type LayerTypeID string

const (
	DenseLayerTypeID   LayerTypeID = "dense"
	FlattenLayerTypeID LayerTypeID = "flatten"
	SoftmaxLayerTypeID LayerTypeID = "softmax"
)

// ActivationTypeID identifies a built-in activation.
type ActivationTypeID string

const (
	LinearActivationTypeID  ActivationTypeID = "linear"
	ReLUActivationTypeID    ActivationTypeID = "relu"
	SigmoidActivationTypeID ActivationTypeID = "sigmoid"
	TanhActivationTypeID    ActivationTypeID = "tanh"
)

// NewActivationByTypeID creates a built-in activation by its type ID.
func NewActivationByTypeID(typeID ActivationTypeID) (Activation, error) {
	switch typeID {
	case LinearActivationTypeID:
		return LinearActivation{}, nil
	case ReLUActivationTypeID:
		return ReLUActivation{}, nil
	case SigmoidActivationTypeID:
		return SigmoidActivation{}, nil
	case TanhActivationTypeID:
		return TanhActivation{}, nil
	default:
		return nil, fmt.Errorf("unknown activation type ID: %s", typeID)
	}
}

// LossTypeID identifies a built-in loss.
type LossTypeID string

const (
	MSELossTypeID                     LossTypeID = "mse"
	CategoricalCrossEntropyLossTypeID LossTypeID = "cce"
	SoftmaxCrossEntropyLossTypeID     LossTypeID = "sce"
)

// NewLossByTypeID creates a built-in loss by its type ID.
func NewLossByTypeID(typeID LossTypeID) (Loss, error) {
	switch typeID {
	case MSELossTypeID:
		return MSELoss{}, nil
	case CategoricalCrossEntropyLossTypeID:
		return CategoricalCrossEntropyLoss{}, nil
	case SoftmaxCrossEntropyLossTypeID:
		return SoftmaxCrossEntropyLoss{}, nil
	default:
		return nil, fmt.Errorf("unknown loss type ID %s", typeID)
	}
}

// InitializerTypeID identifies a built-in layer initializer.
type InitializerTypeID string

const (
	HeInitializerTypeID     InitializerTypeID = "he"
	XavierInitializerTypeID InitializerTypeID = "xavier"
)

// NewInitializerByTypeID creates a built-in initializer by its type ID.
func NewInitializerByTypeID(typeID InitializerTypeID) (Initializer, error) {
	switch typeID {
	case HeInitializerTypeID:
		return HeInitializer{}, nil
	case XavierInitializerTypeID:
		return XavierInitializer{}, nil
	default:
		return nil, fmt.Errorf("unknown initializer type ID: %s", typeID)
	}
}

// TransformationTypeID identifies a built-in branch output transformation.
type TransformationTypeID string

const (
	SoftmaxTransformationTypeID TransformationTypeID = "softmax"
)

// NewTransformationByTypeID creates a built-in output transformation by its type ID.
func NewTransformationByTypeID(typeID TransformationTypeID) (Transformation, error) {
	switch typeID {
	case SoftmaxTransformationTypeID:
		return SoftmaxTransformation{}, nil
	default:
		return nil, fmt.Errorf("unknown transformation type ID: %s", typeID)
	}
}
