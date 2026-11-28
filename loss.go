package neuraljgo

import (
	"fmt"
)

type Loss interface {
	Forward(predicted *Tensor, target *Tensor) (float64, error)
	Gradient(predicted *Tensor, target *Tensor) (*Tensor, error)
}

// LossWithTypeID is implemented by losses that can be represented in a ModelDTO.
type LossWithTypeID interface {
	Loss
	TypeID() LossTypeID
}

// NewLossByTypeID creates a built-in loss by its type ID.
func NewLossByTypeID(typeID LossTypeID) (Loss, error) {
	switch typeID {
	case MSELossTypeID:
		return MSELoss{}, nil
	case CrossEntropyLossTypeID:
		return CrossEntropyLoss{}, nil
	case SoftmaxCrossEntropyLossTypeID:
		return SoftmaxCrossEntropyLoss{}, nil
	default:
		return nil, fmt.Errorf("%w: unknown loss type ID %q", ErrInvalidInput, typeID)
	}
}

func requireLossInput(predicted *Tensor, target *Tensor) error {
	if predicted == nil {
		return fmt.Errorf("%w: predicted/logits tensor is nil", ErrInvalidInput)
	}
	if err := predicted.shape.validateWithRank(1); err != nil {
		return fmt.Errorf("%w: predicted/logits tensor: %v", ErrInvalidInput, err)
	}
	if target == nil {
		return fmt.Errorf("%w: target tensor is nil", ErrInvalidInput)
	}
	if err := target.shape.validateWithRank(1); err != nil {
		return fmt.Errorf("%w: target tensor: %v", ErrInvalidInput, err)
	}
	if predicted.Size() != target.Size() {
		return fmt.Errorf("%w: predicted/logits and target tensors size mismatch: %d != %d", ErrInvalidInput, predicted.Size(), target.Size())
	}

	if predicted.DataSize() != target.DataSize() {
		return fmt.Errorf("fatal internal error: predicted/logits and target tensors data size mismatch: %d != %d", predicted.DataSize(), target.DataSize())
	}

	if predicted.Size() != predicted.DataSize() {
		return fmt.Errorf("fatal internal error: predicted tensor size and data size mismatch: %d != %d", predicted.Size(), predicted.DataSize())
	}

	return nil
}
