package neuraljgo

import (
	"fmt"
	"math"
)

// SoftmaxCrossEntropyLoss computes cross-entropy directly
// from unnormalized class scores (logits).
//
// It combines Softmax and Cross Entropy steps together,
// avoiding a separate Softmax backward operation.
//
// Its gradient is calculated with respect to logits: softmax(logits) - target.
type SoftmaxCrossEntropyLoss struct{}

func (SoftmaxCrossEntropyLoss) Forward(logits *Tensor, target *Tensor) (float64, error) {
	if err := requireLossInput(logits, target); err != nil {
		return 0.0, fmt.Errorf("softmax cross entropy loss forward: %w", err)
	}

	logitsVector, err := logits.Vector()
	if err != nil {
		return 0.0, err
	}
	targetVector, err := target.Vector()
	if err != nil {
		return 0.0, err
	}

	if len(logitsVector) == 0 {
		return 0.0, fmt.Errorf("softmax cross entropy loss forward: input vector is empty")
	}

	maxLogit := logitsVector[0]
	for i := 1; i < len(logitsVector); i++ {
		if logitsVector[i] > maxLogit {
			maxLogit = logitsVector[i]
		}
	}

	var expSum float64
	for _, logit := range logitsVector {
		expSum += math.Exp(logit - maxLogit)
	}

	logSumExp := maxLogit + math.Log(expSum)

	var targetLogitSum float64
	for i := range logitsVector {
		targetLogitSum += targetVector[i] * logitsVector[i]
	}

	return logSumExp - targetLogitSum, nil
}

func (SoftmaxCrossEntropyLoss) Gradient(logits *Tensor, target *Tensor) (*Tensor, error) {
	if err := requireLossInput(logits, target); err != nil {
		return nil, fmt.Errorf("softmax cross entropy loss gradient: %w", err)
	}

	targetVector, err := target.Vector()
	if err != nil {
		return nil, err
	}

	if logits.Size() == 0 {
		return nil, fmt.Errorf(
			"softmax cross entropy loss gradient: input vector is empty",
		)
	}

	probabilities, err := logits.Softmax()
	if err != nil {
		return nil, fmt.Errorf("softmax cross entropy loss gradient: %w", err)
	}

	probabilitiesVector, err := probabilities.Vector()
	if err != nil {
		return nil, err
	}

	// dL/dLogits = softmax(logits) - target
	gradVector := make([]float64, len(probabilitiesVector))

	for i := range gradVector {
		gradVector[i] = probabilitiesVector[i] - targetVector[i]
	}

	return NewVector(gradVector), nil
}

var _ Loss = (*SoftmaxCrossEntropyLoss)(nil)
