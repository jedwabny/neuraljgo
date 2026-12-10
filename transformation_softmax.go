package neuraljgo

import "fmt"

// SoftmaxTransformation converts logits into a probability distribution.
type SoftmaxTransformation struct{}

// Apply computes the Softmax probabilities of the input logits.
func (SoftmaxTransformation) Apply(input *Tensor) (*Tensor, error) {
	if input == nil {
		return nil, fmt.Errorf("softmax transformation: input is nil")
	}

	output, err := input.Softmax()
	if err != nil {
		return nil, fmt.Errorf("softmax transformation: %w", err)
	}

	return output, nil
}

func (SoftmaxTransformation) ModelDTO() *ModelTransformationDTO {
	return &ModelTransformationDTO{
		TypeID: SoftmaxTransformationTypeID,
	}
}

var _ Transformation = SoftmaxTransformation{}
