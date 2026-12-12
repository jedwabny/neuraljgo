package neuraljgo

import "errors"

var (
	ErrInvalidInput   = errors.New("neuraljgo: invalid input")
	ErrInvalidNetwork = errors.New("neuraljgo: invalid network")
	ErrInvalidBranch  = errors.New("neuraljgo: invalid branch")
	ErrInvalidLayer   = errors.New("neuraljgo: invalid layer")
	ErrProcessing     = errors.New("neuraljgo: processing error")
	ErrModelLocked    = errors.New("neuraljgo: model is locked")
)
