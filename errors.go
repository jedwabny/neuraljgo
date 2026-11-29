package neuraljgo

import "errors"

var (
	// ErrInvalidInput means that an input argument is invalid, such as nil or an incompatible shape.
	ErrInvalidInput = errors.New("neuraljgo: invalid input")

	// ErrInvalidNetwork means that the network structure is invalid.
	ErrInvalidNetwork = errors.New("neuraljgo: invalid network")

	// ErrInvalidBranch means that a branch or its relationship to the network is invalid.
	ErrInvalidBranch = errors.New("neuraljgo: invalid branch")

	// ErrInvalidOutputHead means that an output head or its relationship to the network is invalid.
	ErrInvalidOutputHead = errors.New("neuraljgo: invalid output head")

	// ErrModelLocked means that an operation would modify trainable parameters of a locked network.
	ErrModelLocked = errors.New("neuraljgo: model is locked")
)
