package neuraljgo

import (
	"fmt"
	"iter"
	"slices"
)

// AddBranch registers a detached branch in the network topology.
//
// By default the branch is registered as the root branch and receives the network input.
// A network can have only one root branch.
//
// WithTopologyPredecessor attaches the branch as a successor of an already registered branch.
// Additional branches can be added to create separate processing paths for individual predictions.
// A branch can have only one predecessor, but may have multiple successors.
//
// Branches without successors (terminal branches) define the network outputs.
//
// The branch must be fully configured before registration and contain at least one layer.
// The input shape of a successor branch must match the output shape of its predecessor.
//
// This method sets the predecessor and successor relationships on the involved branches.
//
// It returns an error if the branch is already registered,
// has existing topology relationships, or violates the network topology constraints.
func (n *Network) AddBranch(branch *Branch, options ...TopologyOption) error {
	if branch == nil {
		return fmt.Errorf("%w: branch is nil", ErrInvalidBranch)
	}

	if branch.id == "" {
		return fmt.Errorf("%w: branch to be added to network must have non-empty ID", ErrInvalidBranch)
	}

	if branch.registered {
		return fmt.Errorf("%w: branch %s is marked as already registered", ErrInvalidBranch, branch.id)
	}

	if branch.predecessor != nil {
		return fmt.Errorf("%w: branch must be detached but %s already has predecessor %s",
			ErrInvalidBranch, branch.id, branch.predecessor.id)
	}

	if len(branch.successors) > 0 {
		return fmt.Errorf("%w: branch must be detached but %s already has successors",
			ErrInvalidBranch, branch.id)
	}

	if len(branch.layers) == 0 {
		return fmt.Errorf("%w: branch %s has zero layers", ErrInvalidBranch, branch.id)
	}

	for i, layer := range branch.layers {
		if layer == nil {
			return fmt.Errorf("%w: branch %s has nil layer at index %d", ErrInvalidBranch, branch.id, i)
		}
	}

	if isSoftmaxLayer(branch.layers[len(branch.layers)-1]) && branch.SoftmaxOutputTransformation() {
		return fmt.Errorf("%w: branch %s has both a final Softmax layer and a Softmax output transformation",
			ErrInvalidBranch, branch.id)
	}

	branches := n.Branches()

	for _, b := range branches {
		if branch == b || branch.id == b.id {
			return fmt.Errorf("%w: branch %s already belongs to network topology", ErrInvalidBranch, branch.id)
		}
	}

	for _, option := range options {
		if err := option(n, branch); err != nil {
			return err
		}
	}

	if branch.predecessor == nil {
		if n.topologyRoot != nil {
			return fmt.Errorf("%w: only one root branch is allowed", ErrInvalidNetwork)
		}
		n.topologyRoot = branch
	}

	branch.registered = true

	return nil
}

// TopologyOption configures how AddBranch attaches a branch to the network topology.
type TopologyOption func(*Network, *Branch) error

// WithTopologyPredecessor configures AddBranch to register the new branch
// as a successor of the already registered branch identified by predecessorID.
func WithTopologyPredecessor(predecessorID BranchID) TopologyOption {
	return func(network *Network, branch *Branch) error {
		if network == nil {
			return fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
		}
		if branch == nil {
			return fmt.Errorf("%w: branch is nil", ErrInvalidBranch)
		}
		if network.topologyRoot == nil {
			return fmt.Errorf("%w: cannot add a successor before registering a root branch", ErrInvalidNetwork)
		}
		if branch.id == BodyBranchID {
			return fmt.Errorf("%w: branch ID %s is reserved for root branch", ErrInvalidBranch, BodyBranchID)
		}

		// Set the topology relationships.

		// Ensure that setting predecessor is not called multiple times.
		if branch.predecessor != nil {
			return fmt.Errorf("%w: branch %s to be added to network topology already has predecessor %s",
				ErrInvalidBranch, branch.id, branch.predecessor.id)
		}
		if predecessorID == "" {
			return fmt.Errorf("%w: predecessor BranchID is empty", ErrInvalidBranch)
		}

		var predecessor *Branch
		for _, candidate := range network.Branches() {
			if candidate.id == predecessorID {
				predecessor = candidate
				break
			}
		}

		if predecessor == nil {
			return fmt.Errorf("%w: predecessor branch %s not found", ErrInvalidBranch, predecessorID)
		}

		predecessorShape, err := predecessor.OutputShape()
		if err != nil {
			return fmt.Errorf("%w: predecessor branch %s output shape: %w", ErrInvalidBranch, predecessorID, err)
		}
		branchShape, err := branch.InputShape()
		if err != nil {
			return fmt.Errorf("%w: successor branch %s input shape: %w", ErrInvalidBranch, branch.id, err)
		}
		if !predecessorShape.Equal(branchShape) {
			return fmt.Errorf(
				"%w: output shape %v of predecessor branch %s does not match input shape %v of successor branch %s",
				ErrInvalidBranch, predecessorShape, predecessorID, branchShape, branch.id)
		}

		// Output transformations are reserved for terminal branches.
		if predecessor.outputTransformation != nil {
			return fmt.Errorf(
				"%w: cannot add branch %s as a successor of branch %s: predecessor has an output transformation",
				ErrInvalidBranch, branch.id, predecessor.id,
			)
		}

		predecessor.successors = append(predecessor.successors, branch)
		branch.predecessor = predecessor

		return nil
	}
}

// TopologyRoot returns the root branch of the network topology.
// It returns nil if the network has no registered root branch.
func (n *Network) TopologyRoot() *Branch {
	return n.topologyRoot
}

// Branches returns the branches in the network topology in depth-first preorder,
// preserving the order of successors.
// The returned slice is independent of the network's topology,
// but its elements reference the original Branch instances.
func (n *Network) Branches() []*Branch {
	var branches []*Branch

	for branch := range n.branchSeq() {
		branches = append(branches, branch)
	}

	return branches
}

// BranchByID finds the branch with the given ID in the network topology.
// It returns the branch and true if a matching branch exists,
// or nil and false otherwise.
func (n *Network) BranchByID(id BranchID) (*Branch, bool) {
	for branch := range n.branchSeq() {
		if branch.id == id {
			return branch, true
		}
	}

	return nil, false
}

// branchSeq returns an iterator over branches in depth-first preorder,
// preserving the order of successors.
func (n *Network) branchSeq() iter.Seq[*Branch] {
	return func(yield func(*Branch) bool) {
		if n.topologyRoot == nil {
			return
		}

		stack := []*Branch{n.topologyRoot}

		for len(stack) > 0 {
			last := len(stack) - 1
			branch := stack[last]
			stack = stack[:last]

			if !yield(branch) {
				return
			}

			// Preserve registration order during traversal.
			for _, v := range slices.Backward(branch.successors) {
				stack = append(stack, v)
			}
		}
	}
}

// validateBranchConformance checks whether a branch in topology
// conforms to forward and backward processing constraints.
//
// It is intended to be called after constructing the network topology
// and before processing the network.
//
// The following constraints must be satisfied:
//
//   - Branch must contain at least one layer.
//   - Only terminal branches may have output transformations.
//   - A Softmax output transformation cannot be configured when
//     the final layer is a Softmax layer.
func validateBranchConformance(branch *Branch) error {
	if branch == nil {
		return fmt.Errorf("%w: branch is nil", ErrInvalidBranch)
	}

	if len(branch.layers) == 0 {
		return fmt.Errorf("%w: branch %s has zero layers", ErrInvalidBranch, branch.id)
	}

	if len(branch.successors) > 0 && branch.outputTransformation != nil {
		return fmt.Errorf("%w: non-terminal branch %s has an output transformation", ErrInvalidBranch, branch.id)
	}

	finalLayer := branch.layers[len(branch.layers)-1]
	if isSoftmaxLayer(finalLayer) && branch.SoftmaxOutputTransformation() {
		return fmt.Errorf("%w: branch %s has both a final Softmax layer and a Softmax output transformation",
			ErrInvalidBranch, branch.id)
	}

	return nil
}
