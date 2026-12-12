package neuraljgo

import "fmt"

// Forward processes the input through branch layers.
//
// The input is cloned so that processing branch does not modify the received tensor.
//
// It applies OutputTransformation, if configured.
func (b *Branch) Forward(input *Tensor) (*Tensor, error) {
	return b.forward(input, false)
}

// forward processes the input through branch layers.
//
// The input is cloned so that processing  branch does not modify the received tensor.
//
// It applies OutputTransformation, if configured.
//
// If storeTrainingCache is true, layers store the data required by Backward.
func (b *Branch) forward(input *Tensor, storeTrainingCache bool) (*Tensor, error) {
	if input == nil {
		return nil, fmt.Errorf("%w: branch %s forward: input tensor is nil", ErrProcessing, b.id)
	}

	if len(b.layers) == 0 {
		return nil, fmt.Errorf("%w: branch %s has zero layers", ErrInvalidBranch, b.id)
	}

	branchInputShape := b.layers[0].InputShape()
	if !input.Shape().Equal(branchInputShape) {
		return nil, fmt.Errorf(
			"%w: branch %s input shape mismatch: expected %v, got %v", ErrInvalidInput, b.id, branchInputShape, input.Shape(),
		)
	}

	x := input.Clone()

	for i, layer := range b.layers {
		if layer == nil {
			return nil, fmt.Errorf("%w: branch %s forward: layer at index %d is nil", ErrProcessing, b.id, i)
		}

		output, err := layer.Forward(x, storeTrainingCache)
		if err != nil {
			return nil, fmt.Errorf("%w: branch %s forward: layer at index %d: %w", ErrProcessing, b.id, i, err)
		}
		if output == nil {
			return nil, fmt.Errorf("%w: branch %s forward: layer at index %d returned a nil tensor", ErrProcessing, b.id, i)
		}

		x = output
	}

	if b.outputTransformation != nil {
		output, err := b.outputTransformation.Apply(x)
		if err != nil {
			return nil, fmt.Errorf("%w: branch %s forward: output transformation: %w", ErrProcessing, b.id, err)
		}
		if output == nil {
			return nil, fmt.Errorf("%w: branch %s forward: output transformation returned a nil tensor", ErrProcessing, b.id)
		}

		x = output
	}

	return x, nil
}
