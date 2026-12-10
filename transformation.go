package neuraljgo

// Transformation represents a tensor operation that produces a transformed result.
type Transformation interface {
	// Apply transforms the input tensor and returns the resulting tensor.
	// It returns an error if the transformation cannot be applied.
	Apply(input *Tensor) (*Tensor, error)

	// ModelDTO returns the representation for model serialization.
	ModelDTO() *ModelTransformationDTO
}
