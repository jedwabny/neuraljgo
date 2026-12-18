package neuraljgo

import (
	"fmt"
	"slices"
)

// Forward processes the input through the branch layers.
//
// Output transformation is not applied.
func (b *Branch) Forward(input *Tensor) (*Tensor, error) {
	return b.forward(input, false)
}

// Predict processes the input through the branch layers.
// and applies its output transformation, if configured.
func (b *Branch) Predict(input *Tensor) (*Tensor, error) {
	output, err := b.forward(input, false)
	if err != nil {
		return nil, err
	}

	if b.outputTransformation == nil {
		return output, nil
	}

	prediction, err := b.outputTransformation.Apply(output)
	if err != nil {
		return nil, fmt.Errorf("%w: branch %s predict: output transformation: %w", ErrProcessing, b.id, err)
	}
	if output == nil {
		return nil, fmt.Errorf("%w: branch %s predict: output transformation returned a nil tensor", ErrProcessing, b.id)
	}

	return prediction, err
}

// forwardWithTrainingCache processes the input through the branch layers,
// retaining data required for backpropagation.
//
// Output transformation is not applied.
//
// In case of processing failure, all branch training caches are cleared.
func (b *Branch) forwardWithTrainingCache(input *Tensor) (*Tensor, error) {
	return b.forward(input, true)
}

// forward processes the input through the branch layers.
//
// Output transformation is not applied.
//
// If withTrainingCache is true, layers retain the data required for backpropagation.
//
// In case of processing failure during cache-storing execution,
// all branch training caches are cleared.
func (b *Branch) forward(input *Tensor, withTrainingCache bool) (*Tensor, error) {
	succeeded := false

	if withTrainingCache {
		b.clearTrainingCache()

		defer func() {
			if !succeeded {
				b.clearTrainingCache()
			}
		}()

	}

	if input == nil {
		return nil, fmt.Errorf("%w: branch %s forward: input tensor is nil", ErrInvalidInput, b.id)
	}

	if len(b.layers) == 0 {
		return nil, fmt.Errorf("%w: branch %s has zero layers", ErrInvalidBranch, b.id)
	}

	branchInputShape := b.layers[0].InputShape()
	if !input.Shape().Equal(branchInputShape) {
		return nil, fmt.Errorf(
			"%w: branch %s forward: input shape mismatch: expected %v, got %v",
			ErrInvalidInput, b.id, branchInputShape, input.Shape(),
		)
	}

	x := input.Clone()

	for i, layer := range b.layers {
		if !x.Shape().Equal(layer.InputShape()) {
			return nil, fmt.Errorf(
				"%w: branch %s forward: layer at index %d input shape mismatch: expected %v, got %v",
				ErrInvalidInput, b.id, i, layer.InputShape(), x.Shape(),
			)
		}

		var output *Tensor
		var err error

		if withTrainingCache {
			output, err = layer.forwardWithTrainingCache(x)
		} else {
			output, err = layer.Forward(x)
		}

		if err != nil {
			return nil, fmt.Errorf("%w: branch %s forward: layer at index %d: %w", ErrProcessing, b.id, i, err)
		}
		if output == nil {
			return nil, fmt.Errorf("%w: branch %s forward: layer at index %d returned a nil tensor", ErrProcessing, b.id, i)
		}

		x = output
	}

	succeeded = true

	return x, nil
}

// backward propagates the output gradient through the branch layers in reverse order.
//
// The output gradient must match the raw output shape of the final layer
// from the corresponding forwardWithTrainingCache call.
//
// It returns the gradient with respect to the branch input.
// Trainable parameter gradients are retained by the individual layers.
//
// Backward processing requires a successful forwardWithTrainingCache call.
// Calling backward consumes the training cache, regardless of whether
// backward processing succeeds or fails.
//
// Output transformation is not included in backpropagation.
func (b *Branch) backward(outputGrad *Tensor) (*Tensor, error) {
	defer b.clearTrainingCache()

	if outputGrad == nil {
		return nil, fmt.Errorf("%w: branch %s backward: output gradient is nil", ErrInvalidInput, b.id)
	}

	if len(b.layers) == 0 {
		return nil, fmt.Errorf("%w: branch %s backward: branch has zero layers", ErrInvalidBranch, b.id)
	}

	branchOutputShape := b.layers[len(b.layers)-1].OutputShape()
	if !outputGrad.Shape().Equal(branchOutputShape) {
		return nil, fmt.Errorf(
			"%w: branch %s backward: output gradient shape mismatch: expected %v, got %v",
			ErrInvalidInput, b.id, branchOutputShape, outputGrad.Shape(),
		)
	}

	gradient := outputGrad.Clone()

	for i, layer := range slices.Backward(b.layers) {
		inputGrad, err := layer.backward(gradient)
		if err != nil {
			return nil, fmt.Errorf("%w: branch %s backward: layer at index %d: %w", ErrProcessing, b.id, i, err)
		}

		if inputGrad == nil {
			return nil, fmt.Errorf("%w: branch %s backward: layer at index %d returned a nil input gradient", ErrProcessing, b.id, i)
		}

		if !inputGrad.Shape().Equal(layer.InputShape()) {
			return nil, fmt.Errorf(
				"%w: branch %s backward: layer at index %d returned unexpected input gradient shape: expected %v, got %v",
				ErrProcessing, b.id, i, layer.InputShape(), inputGrad.Shape(),
			)
		}

		gradient = inputGrad
	}

	return gradient, nil
}

// applyGradients applies the accumulated parameter gradients
// to every layer in the branch using the given optimizer.
//
// It must be called after a successful backward operation.
// Layers without trainable parameters may implement this as a no-op.
func (b *Branch) applyGradients(optimizer Optimizer) error {
	if optimizer == nil {
		return fmt.Errorf("%w: branch %s apply gradients: optimizer is nil", ErrInvalidInput, b.id)
	}

	if len(b.layers) == 0 {
		return fmt.Errorf("%w: branch %s apply gradients: branch has zero layers", ErrInvalidBranch, b.id)
	}

	for i, layer := range b.layers {
		if err := layer.applyGradients(optimizer); err != nil {
			return fmt.Errorf("%w: branch %s apply gradients: layer at index %d: %w", ErrProcessing, b.id, i, err)
		}
	}

	return nil
}
