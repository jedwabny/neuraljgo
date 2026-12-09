package neuraljgo

import "fmt"

// AddBranch adds a detached branch to the network topology.
//
// By default the branch is registered as the root branch and receives the network input.
// A network can have only one root branch. Additional branches can be added
// to create separate processing paths for individual predictions.
//
// WithPredecessor adds the branch as a successor of an already registered branch.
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
		return fmt.Errorf("%w: branch %s to be added to network topology already has predecessor %s",
			ErrInvalidBranch, branch.id, branch.predecessor.id)
	}

	if len(branch.successors) > 0 {
		return fmt.Errorf("%w: branch %s to be added to network topology already has successors",
			ErrInvalidBranch, branch.id)
	}

	if len(branch.layers) == 0 {
		return fmt.Errorf("%w: branch %s has zero layers", ErrInvalidBranch, branch.id)
	}

	branches := n.orderedBranches()
	for _, b := range branches {
		if branch.id == b.id {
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
			return fmt.Errorf("%w: network already has a root branch %s", ErrInvalidNetwork, n.topologyRoot.id)
		}
		n.topologyRoot = branch
	}

	branch.registered = true

	return nil
}

// TopologyOption configures how AddBranch attaches a branch to the network topology.
type TopologyOption func(*Network, *Branch) error

// WithPredecessor configures AddBranch to register the new branch
// as a successor of the already registered branch identified by predecessorID.
func WithPredecessor(predecessorID BranchID) TopologyOption {
	return func(network *Network, branch *Branch) error {
		if network.topologyRoot == nil {
			return fmt.Errorf("%w: cannot add a successor before registering a root branch", ErrInvalidNetwork)
		}
		if predecessorID == "" {
			return fmt.Errorf("%w: predecessor BranchID is empty", ErrInvalidBranch)
		}

		var predecessor *Branch
		for _, candidate := range network.orderedBranches() {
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
			return fmt.Errorf("%w: branch %s output shape error: %w", ErrInvalidBranch, predecessorID, err)
		}
		branchShape, err := branch.InputShape()
		if err != nil {
			return fmt.Errorf("%w: branch %s input shape error: %w", ErrInvalidBranch, branch.id, err)
		}
		if !predecessorShape.Equal(branchShape) {
			return fmt.Errorf("%w: The output shape %v of predecessor branch %s does not match the input shape %v of successor branch %s",
				ErrInvalidBranch, predecessorShape, predecessorID, branchShape, branch.id)
		}

		// Set the topology relationships.
		// Ensure that WithPredecessor is not called multiple times.
		if branch.predecessor != nil {
			return fmt.Errorf("%w: branch %s to be added to network topology already has predecessor %s",
				ErrInvalidBranch, branch.id, branch.predecessor.id)
		}
		predecessor.successors = append(predecessor.successors, branch)
		branch.predecessor = predecessor

		return nil
	}
}

// orderedBranches returns all branches in breadth-first (BFS) order.
// Each branch appears before its successors, whose order follows
// the order in which they were registered with AddBranch.
func (n *Network) orderedBranches() []*Branch {
	if n.topologyRoot == nil {
		return nil
	}

	ordered := make([]*Branch, 0)
	visited := make(map[*Branch]struct{})
	queue := []*Branch{n.topologyRoot}

	for len(queue) > 0 {
		branch := queue[0]
		queue = queue[1:]

		if branch == nil {
			continue
		}

		if _, exists := visited[branch]; exists {
			continue
		}

		visited[branch] = struct{}{}
		ordered = append(ordered, branch)
		queue = append(queue, branch.successors...)
	}

	return ordered
}
