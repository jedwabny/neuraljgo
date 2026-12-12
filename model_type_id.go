package neuraljgo

import "fmt"

type LayerTypeID string

const (
	DenseLayerTypeID   LayerTypeID = "dense"
	FlattenLayerTypeID LayerTypeID = "flatten"
	SoftmaxLayerTypeID LayerTypeID = "softmax"
)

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

type InitializerTypeID string

const (
	HeInitializerTypeID     InitializerTypeID = "he"
	XavierInitializerTypeID InitializerTypeID = "xavier"
)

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
