package neuraljgo

import "fmt"

// BranchID uniquely identifies a branch within a Network.
type BranchID string

// BodyBranchID is a conventional identifier for a branch used as a model body.
// It has no special meaning to Network; branches are otherwise treated uniformly.
const BodyBranchID BranchID = "body"

// Branch is a sequential processing path within a Network.
// Its predecessors provide its input, and its successors consume its output.
type Branch struct {
	ID BranchID

	// Topology relationships are private so Network can maintain their consistency.
	// Multiple predecessors are reserved for future DAG support; the current
	// execution engine requires every non-input branch to have exactly one.
	predecessors []*Branch
	successors   []*Branch
	network      *Network

	Layers []Layer

	// OutputTransform is applied only when this branch is a network output.
	// It is not part of the differentiable computation used by Learn.
	OutputTransform OutputTransform
}

// Predecessors returns a copy of the branches that provide input to b.
func (b *Branch) Predecessors() []*Branch {
	if b == nil {
		return nil
	}
	return append([]*Branch(nil), b.predecessors...)
}

// Successors returns a copy of the branches that consume b's output.
func (b *Branch) Successors() []*Branch {
	if b == nil {
		return nil
	}
	return append([]*Branch(nil), b.successors...)
}

// NewBranch creates a detached branch with the given ID.
// Register it with a Network using AddInputBranch or AddSuccessorBranch.
func NewBranch(id BranchID) *Branch {
	return &Branch{ID: id, Layers: make([]Layer, 0, 10)}
}

// Reset reinitializes trainable parameters in every layer in this branch.
func (b *Branch) Reset() error {
	if b == nil {
		return nil
	}
	for layerIndex, layer := range b.Layers {
		if layer == nil {
			continue
		}
		if err := layer.Reset(); err != nil {
			return fmt.Errorf("branch %q layer %d reset: %w", b.ID, layerIndex, err)
		}
	}
	return nil
}

// ClearTrainingCache clears the cache of every layer in this branch without
// changing layer parameters.
func (b *Branch) ClearTrainingCache() {
	if b == nil {
		return
	}
	for _, layer := range b.Layers {
		if layer != nil {
			layer.ClearTrainingCache()
		}
	}
}

// AddInputBranch registers branch as a branch that receives the Network input.
// The branch and all of its successors must be detached from every Network.
func (n *Network) AddInputBranch(branch *Branch) error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	if branch == nil {
		return fmt.Errorf("%w: input branch is nil", ErrInvalidBranch)
	}
	if len(branch.predecessors) != 0 {
		return fmt.Errorf("%w: input branch %q must not have predecessors", ErrInvalidBranch, branch.ID)
	}
	subgraph, err := n.validateDetachedSubgraph(branch)
	if err != nil {
		return err
	}

	n.inputBranches = append(n.inputBranches, branch)
	for _, item := range subgraph {
		item.network = n
	}
	if err := n.Validate(); err != nil {
		n.inputBranches = n.inputBranches[:len(n.inputBranches)-1]
		for _, item := range subgraph {
			item.network = nil
		}
		return err
	}
	return nil
}

// AddSuccessorBranch registers successor as a successor of predecessor.
// The current execution engine supports exactly one predecessor per branch.
// Multiple predecessors are reserved for future DAG support.
func (n *Network) AddSuccessorBranch(predecessor, successor *Branch) error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	if predecessor == nil || predecessor.network != n {
		return fmt.Errorf("%w: predecessor branch does not belong to the network", ErrInvalidBranch)
	}
	if successor == nil {
		return fmt.Errorf("%w: successor branch is nil", ErrInvalidBranch)
	}
	if len(successor.predecessors) != 0 {
		return fmt.Errorf("%w: successor branch %q already has a predecessor", ErrInvalidBranch, successor.ID)
	}
	subgraph, err := n.validateDetachedSubgraph(successor)
	if err != nil {
		return err
	}

	predecessor.successors = append(predecessor.successors, successor)
	successor.predecessors = append(successor.predecessors, predecessor)
	for _, item := range subgraph {
		item.network = n
	}
	if err := n.Validate(); err != nil {
		predecessor.successors = removeBranchReference(predecessor.successors, successor)
		successor.predecessors = removeBranchReference(successor.predecessors, predecessor)
		for _, item := range subgraph {
			item.network = nil
		}
		return err
	}
	return nil
}

// validateDetachedSubgraph checks that root and all of its successors are detached,
// internally consistent, acyclic, and have unique IDs not used by this Network.
func (n *Network) validateDetachedSubgraph(root *Branch) ([]*Branch, error) {
	branches := make([]*Branch, 0)
	visited := make(map[*Branch]struct{})
	active := make(map[*Branch]struct{})
	ids := make(map[BranchID]struct{})

	for _, existing := range n.orderedBranches() {
		ids[existing.ID] = struct{}{}
	}

	var visit func(branch, expectedPredecessor *Branch) error
	visit = func(branch, expectedPredecessor *Branch) error {
		if branch == nil {
			return fmt.Errorf("%w: detached topology contains a nil branch", ErrInvalidBranch)
		}
		if _, exists := active[branch]; exists {
			return fmt.Errorf("%w: detached topology contains a cycle at branch %q", ErrInvalidBranch, branch.ID)
		}
		if _, exists := visited[branch]; exists {
			return fmt.Errorf("%w: detached branch %q is reachable through multiple paths; multiple predecessors are not implemented",
				ErrInvalidBranch, branch.ID)
		}
		if branch.network != nil {
			return fmt.Errorf("%w: branch %q already belongs to a network", ErrInvalidBranch, branch.ID)
		}
		if branch.ID == "" {
			return fmt.Errorf("%w: branch ID is empty", ErrInvalidBranch)
		}
		if _, exists := ids[branch.ID]; exists {
			return fmt.Errorf("%w: duplicate branch ID %q", ErrInvalidBranch, branch.ID)
		}
		ids[branch.ID] = struct{}{}

		if len(branch.predecessors) > 1 {
			return fmt.Errorf("%w: detached branch %q has multiple predecessors; multiple-predecessor execution is not implemented",
				ErrInvalidBranch, branch.ID)
		}
		if expectedPredecessor == nil {
			if len(branch.predecessors) != 0 {
				return fmt.Errorf("%w: detached root branch %q has predecessors", ErrInvalidBranch, branch.ID)
			}
		} else if len(branch.predecessors) != 1 || branch.predecessors[0] != expectedPredecessor {
			return fmt.Errorf("%w: predecessor relationship for detached branch %q is inconsistent",
				ErrInvalidBranch, branch.ID)
		}

		active[branch] = struct{}{}
		branches = append(branches, branch)
		successors := make(map[*Branch]struct{}, len(branch.successors))
		for _, next := range branch.successors {
			if next == nil {
				return fmt.Errorf("%w: branch %q contains a nil successor", ErrInvalidBranch, branch.ID)
			}
			if _, duplicate := successors[next]; duplicate {
				return fmt.Errorf("%w: branch %q contains duplicate successor %q", ErrInvalidBranch, branch.ID, next.ID)
			}
			successors[next] = struct{}{}
			if !containsBranchReference(next.predecessors, branch) {
				return fmt.Errorf("%w: successor relationship from %q to %q is not reciprocal",
					ErrInvalidBranch, branch.ID, next.ID)
			}
			if err := visit(next, branch); err != nil {
				return err
			}
		}
		delete(active, branch)
		visited[branch] = struct{}{}
		return nil
	}

	if err := visit(root, nil); err != nil {
		return nil, err
	}
	return branches, nil
}

// RemoveInputBranch unregisters branch as a Network input branch.
// Its successor topology remains attached to it but is detached from the Network.
func (n *Network) RemoveInputBranch(branch *Branch) error {
	if n == nil || branch == nil {
		return fmt.Errorf("%w: network and input branch must not be nil", ErrInvalidBranch)
	}
	for i, existing := range n.inputBranches {
		if existing != branch {
			continue
		}
		for _, item := range collectSuccessorSubgraph(branch) {
			item.network = nil
		}
		n.inputBranches = append(n.inputBranches[:i], n.inputBranches[i+1:]...)
		return nil
	}
	return fmt.Errorf("%w: branch %q is not a network input branch", ErrInvalidBranch, branch.ID)
}

// RemoveSuccessorBranch removes the relationship from predecessor to successor.
// The successor and its descendants become detached from the Network.
func (n *Network) RemoveSuccessorBranch(predecessor, successor *Branch) error {
	if n == nil || predecessor == nil || successor == nil {
		return fmt.Errorf("%w: network, predecessor and successor must not be nil", ErrInvalidBranch)
	}
	if predecessor.network != n {
		return fmt.Errorf("%w: predecessor branch %q does not belong to the network", ErrInvalidBranch, predecessor.ID)
	}
	if !containsBranchReference(predecessor.successors, successor) ||
		!containsBranchReference(successor.predecessors, predecessor) {
		return fmt.Errorf("%w: branch relationship from %q to %q does not exist or is inconsistent",
			ErrInvalidBranch, predecessor.ID, successor.ID)
	}

	predecessor.successors = removeBranchReference(predecessor.successors, successor)
	successor.predecessors = removeBranchReference(successor.predecessors, predecessor)
	for _, item := range collectSuccessorSubgraph(successor) {
		item.network = nil
	}
	return nil
}

func collectSuccessorSubgraph(root *Branch) []*Branch {
	branches := make([]*Branch, 0)
	visited := make(map[*Branch]struct{})
	queue := []*Branch{root}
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
		branches = append(branches, branch)
		queue = append(queue, branch.successors...)
	}
	return branches
}

// InputBranches returns a copy of the branches connected directly to the Network input.
func (n *Network) InputBranches() []*Branch {
	if n == nil {
		return nil
	}
	return append([]*Branch(nil), n.inputBranches...)
}

// OutputBranches returns the terminal branches in the Network.
// A branch is an output branch when it has no successors.
func (n *Network) OutputBranches() []*Branch {
	if n == nil {
		return nil
	}
	outputs := make([]*Branch, 0)
	for _, branch := range n.orderedBranches() {
		if len(branch.successors) == 0 {
			outputs = append(outputs, branch)
		}
	}
	return outputs
}

// Branches returns a copy of all branches in deterministic topological order.
func (n *Network) Branches() []*Branch {
	if n == nil {
		return nil
	}
	return append([]*Branch(nil), n.orderedBranches()...)
}

// Branch returns the network branch with the given ID.
func (n *Network) Branch(id BranchID) (*Branch, bool) {
	if n == nil {
		return nil, false
	}
	for _, branch := range n.orderedBranches() {
		if branch.ID == id {
			return branch, true
		}
	}
	return nil, false
}

// BranchOutputShape returns the shape produced by the branch's sequential layers.
// If the branch and its predecessors contain no layers, it returns the Network input shape.
func (n *Network) BranchOutputShape(id BranchID) (Shape, error) {
	if err := n.Validate(); err != nil {
		return nil, err
	}
	branch, ok := n.Branch(id)
	if !ok {
		return nil, fmt.Errorf("%w: branch %q does not exist", ErrInvalidBranch, id)
	}
	return n.branchOutputShape(branch), nil
}

func (n *Network) branchOutputShape(branch *Branch) Shape {
	visited := make(map[*Branch]struct{})
	for current := branch; current != nil; {
		if _, exists := visited[current]; exists {
			return nil
		}
		visited[current] = struct{}{}
		if len(current.Layers) > 0 {
			return current.Layers[len(current.Layers)-1].OutputShape()
		}
		if len(current.predecessors) == 0 {
			break
		}
		// TODO(dag): The current execution engine supports one predecessor.
		// A future multi-input branch needs an explicit merge operation and
		// a shape contract for combining all predecessor outputs.
		current = current.predecessors[0]
	}
	return n.inputShape.Clone()
}

func (n *Network) containsBranch(branch *Branch) bool {
	return n != nil && branch != nil && branch.network == n
}

func containsBranchReference(branches []*Branch, target *Branch) bool {
	for _, branch := range branches {
		if branch == target {
			return true
		}
	}
	return false
}

func removeBranchReference(branches []*Branch, target *Branch) []*Branch {
	for i, branch := range branches {
		if branch == target {
			return append(branches[:i], branches[i+1:]...)
		}
	}
	return branches
}

// orderedBranches returns a deterministic topological ordering of the Network.
// Input branch order and successor registration order break ties.
func (n *Network) orderedBranches() []*Branch {
	if n == nil {
		return nil
	}
	ordered := make([]*Branch, 0)
	queue := append([]*Branch(nil), n.inputBranches...)
	inDegree := make(map[*Branch]int)
	for _, branch := range queue {
		if branch != nil {
			inDegree[branch] = len(branch.predecessors)
		}
	}
	visited := make(map[*Branch]struct{})
	for len(queue) > 0 {
		branch := queue[0]
		queue = queue[1:]
		if branch == nil || inDegree[branch] != 0 {
			continue
		}
		if _, exists := visited[branch]; exists {
			continue
		}
		visited[branch] = struct{}{}
		ordered = append(ordered, branch)
		for _, successor := range branch.successors {
			if successor == nil {
				continue
			}
			if _, initialized := inDegree[successor]; !initialized {
				inDegree[successor] = len(successor.predecessors)
			}
			inDegree[successor]--
			if inDegree[successor] == 0 {
				queue = append(queue, successor)
			}
		}
	}
	return ordered
}

// Validate checks branch topology, layer shape compatibility and output transforms.
func (n *Network) Validate() error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	if err := n.inputShape.validateWithMaxTensorRank(); err != nil {
		return fmt.Errorf("%w: input shape: %v", ErrInvalidNetwork, err)
	}
	if len(n.inputBranches) == 0 {
		return fmt.Errorf("%w: network has no input branches", ErrInvalidNetwork)
	}

	branchIDs := make(map[BranchID]*Branch)
	visited := make(map[*Branch]struct{})
	active := make(map[*Branch]struct{})
	inputSet := make(map[*Branch]struct{}, len(n.inputBranches))
	for _, branch := range n.inputBranches {
		if branch == nil {
			return fmt.Errorf("%w: input branch is nil", ErrInvalidNetwork)
		}
		if _, duplicate := inputSet[branch]; duplicate {
			return fmt.Errorf("%w: input branch %q is registered more than once", ErrInvalidNetwork, branch.ID)
		}
		inputSet[branch] = struct{}{}
		if len(branch.predecessors) != 0 {
			return fmt.Errorf("%w: input branch %q must not have predecessors", ErrInvalidNetwork, branch.ID)
		}
	}

	var visit func(branch, expectedPredecessor *Branch, inputShape Shape) error
	visit = func(branch, expectedPredecessor *Branch, inputShape Shape) error {
		if branch == nil {
			return fmt.Errorf("%w: successor branch is nil", ErrInvalidNetwork)
		}
		if _, exists := active[branch]; exists {
			return fmt.Errorf("%w: cycle detected at branch %q", ErrInvalidNetwork, branch.ID)
		}
		if _, exists := visited[branch]; exists {
			return fmt.Errorf("%w: branch %q is reachable through more than one path; multiple predecessors are not implemented",
				ErrInvalidNetwork, branch.ID)
		}
		if branch.network != n {
			return fmt.Errorf("%w: branch %q is not registered with this network", ErrInvalidNetwork, branch.ID)
		}
		if len(branch.predecessors) > 1 {
			// TODO(dag): The public topology uses plural predecessors, but
			// multi-input execution and gradient distribution are not implemented.
			return fmt.Errorf("%w: branch %q has %d predecessors; multiple-predecessor execution is not implemented",
				ErrInvalidNetwork, branch.ID, len(branch.predecessors))
		}
		if expectedPredecessor == nil {
			if len(branch.predecessors) != 0 {
				return fmt.Errorf("%w: input branch %q has predecessors", ErrInvalidNetwork, branch.ID)
			}
			if _, isInput := inputSet[branch]; !isInput {
				return fmt.Errorf("%w: branch %q has no predecessor and is not registered as an input branch",
					ErrInvalidNetwork, branch.ID)
			}
		} else {
			if len(branch.predecessors) != 1 || branch.predecessors[0] != expectedPredecessor {
				return fmt.Errorf("%w: predecessor reference of branch %q does not match its registration",
					ErrInvalidNetwork, branch.ID)
			}
			if _, isInput := inputSet[branch]; isInput {
				return fmt.Errorf("%w: branch %q is both an input branch and a successor",
					ErrInvalidNetwork, branch.ID)
			}
		}
		if branch.ID == "" {
			return fmt.Errorf("%w: branch has an empty ID", ErrInvalidNetwork)
		}
		if previous, exists := branchIDs[branch.ID]; exists {
			return fmt.Errorf("%w: duplicate branch ID %q (branches %p and %p)",
				ErrInvalidNetwork, branch.ID, previous, branch)
		}
		branchIDs[branch.ID] = branch
		active[branch] = struct{}{}

		currentShape := inputShape.Clone()
		for layerIndex, layer := range branch.Layers {
			if layer == nil {
				return fmt.Errorf("%w: branch %q has nil layer at index %d",
					ErrInvalidBranch, branch.ID, layerIndex)
			}
			if !layer.InputShape().Equal(currentShape) {
				return fmt.Errorf("%w: branch %q layer %d input shape mismatch: expected %v, got %v",
					ErrInvalidBranch, branch.ID, layerIndex, currentShape, layer.InputShape())
			}
			currentShape = layer.OutputShape()
			if err := currentShape.validateWithMaxTensorRank(); err != nil {
				return fmt.Errorf("%w: branch %q layer %d output shape: %v",
					ErrInvalidBranch, branch.ID, layerIndex, err)
			}
		}
		if branch.OutputTransform != nil {
			if branch.OutputTransform.TypeID() == "" {
				return fmt.Errorf("%w: branch %q output transform has an empty type ID",
					ErrInvalidBranch, branch.ID)
			}
			if len(branch.successors) > 0 {
				return fmt.Errorf("%w: branch %q has an output transform but is not a terminal branch",
					ErrInvalidBranch, branch.ID)
			}
		}

		successorSet := make(map[*Branch]struct{}, len(branch.successors))
		for _, successor := range branch.successors {
			if successor == nil {
				return fmt.Errorf("%w: branch %q contains a nil successor", ErrInvalidNetwork, branch.ID)
			}
			if _, duplicate := successorSet[successor]; duplicate {
				return fmt.Errorf("%w: branch %q contains successor %q more than once",
					ErrInvalidNetwork, branch.ID, successor.ID)
			}
			successorSet[successor] = struct{}{}
			if !containsBranchReference(successor.predecessors, branch) {
				return fmt.Errorf("%w: successor relationship from %q to %q is not reciprocal",
					ErrInvalidNetwork, branch.ID, successor.ID)
			}
			if err := visit(successor, branch, currentShape); err != nil {
				return err
			}
		}
		delete(active, branch)
		visited[branch] = struct{}{}
		return nil
	}

	for _, branch := range n.inputBranches {
		if err := visit(branch, nil, n.inputShape); err != nil {
			return err
		}
	}
	return nil
}
