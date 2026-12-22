package neuraljgo

import "errors"

var (
	ErrInvalidInput      = errors.New("invalid input")
	ErrInvalidNetwork    = errors.New("invalid network")
	ErrInvalidBranch     = errors.New("invalid branch")
	ErrInvalidLayer      = errors.New("invalid layer")
	ErrInvalidGradient   = errors.New("invalid gradient")
	ErrBuilder           = errors.New("builder error")
	ErrLearningObjective = errors.New("learning objective")
	ErrProcessing        = errors.New("processing error")
	ErrModelLocked       = errors.New("model is locked")
)
