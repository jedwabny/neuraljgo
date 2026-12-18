package neuraljgo

type Layer interface {
	// Forward computes the output of the layer for the given input tensor.
	//
	// Each layer defines its own input and output shape requirements.
	//
	// Processing does not modify the input tensor.
	Forward(input *Tensor) (*Tensor, error)

	// forwardWithTrainingCache computes the output while retaining intermediate
	// data required by backward.
	//
	// In case of processing failure, training cache is not populated.
	//
	// Processing does not modify the input tensor.
	forwardWithTrainingCache(input *Tensor) (*Tensor, error)

	// backward propagates the output gradient through the layer.
	//
	// The output gradient must have the same shape as the output
	// by the corresponding forwardWithTrainingCache call.
	// The returned gradient has the same shape as the input tensor passed to that call.
	//
	// Calling backward consumes the training cache, whether it succeeds or fails.
	backward(outputGrad *Tensor) (*Tensor, error)

	// applyGradients applies accumulated parameter gradients using the given optimizer.
	applyGradients(optimizer Optimizer) error

	// Specification returns the layer specification for model serialization.
	Specification() *ModelLayerSpecificationDTO

	// Parameters returns the layer parameters for model serialization.
	Parameters() *ModelLayerParametersDTO

	// RestoreParameters restores the layer parameters from a DTO.
	// It returns an error if the parameters do not match the layer structure.
	restoreParameters(*ModelLayerParametersDTO) error

	// InputShape returns a copy of the input shape.
	InputShape() Shape

	// OutputShape returns a copy of the output shape.
	OutputShape() Shape

	// clearTrainingCache removes the cached data stored by the cached forward execution.
	clearTrainingCache()

	// reset reinitializes trainable parameters and clears data retained for backpropagation.
	reset() error
}

type TrainingCache struct {
	Input  *Tensor
	Output *Tensor
}

// isSoftmaxLayer reports whether layer is an ordinary Softmax layer.
func isSoftmaxLayer(layer Layer) bool {
	_, ok := layer.(*SoftmaxLayer)
	return ok
}
