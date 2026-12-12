package neuraljgo

import "fmt"

// Predict performs a forward pass for the given input
// and returns the predictions for all terminal branches.
func (n *Network) Predict(input *Tensor) (map[BranchID]*Tensor, error) {
	return n.forward(input, false)
}

// forward processes all branches in the network topology
// and returns the outputs of terminal branches.
//
// If storeTrainingCache is true, the data required by backpropagation is stored.
func (n *Network) forward(input *Tensor, storeTrainingCache bool) (map[BranchID]*Tensor, error) {
	if input == nil {
		return nil, fmt.Errorf("%w: network forward: input tensor is nil", ErrProcessing)
	}
	if n.topologyRoot == nil {
		return nil, fmt.Errorf("%w: network forward: topology root is nil", ErrInvalidNetwork)
	}

	root := n.topologyRoot
	branches := n.Branches()

	predictions := make(map[BranchID]*Tensor)
	branchOutputs := make(map[*Branch]*Tensor, len(branches))

	for _, branch := range branches {
		var branchInput *Tensor

		if branch == root {
			branchInput = input
		} else {
			var exists bool
			branchInput, exists = branchOutputs[branch.predecessor]
			if !exists {
				return nil, fmt.Errorf(
					"%w: network forward: output of predecessor for branch %s is unavailable", ErrProcessing, branch.id,
				)
			}
		}

		branchOutput, err := branch.forward(branchInput, storeTrainingCache)
		if err != nil {
			return nil, fmt.Errorf("%w: network forward: branch %s: %w", ErrProcessing, branch.id, err)
		}

		// Branch without successors is a terminal branch
		if len(branch.successors) == 0 {
			predictions[branch.id] = branchOutput
		} else {
			branchOutputs[branch] = branchOutput
		}
	}

	return predictions, nil
}
