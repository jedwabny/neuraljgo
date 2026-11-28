package neuraljgo

import "fmt"

// BranchID uniquely identifies a branch within a Network.
type BranchID string

// BodyBranchID identifies the root branch of a Network.
const BodyBranchID BranchID = "body"

// Branch is a sequential processing path within a Network.
// Its input is the output of Parent. The body branch is the root and has no parent.
type Branch struct {
	ID     BranchID
	Parent *Branch
	Layers []Layer
}

// NewBranch creates a branch with the given ID and parent.
// The branch is not added to a Network; use Network.AddBranch to register it.
func NewBranch(id BranchID, parent *Branch) *Branch {
	return &Branch{
		ID:     id,
		Parent: parent,
		Layers: make([]Layer, 0, 10),
	}
}

// Reset resets every layer in the branch.
func (b *Branch) Reset() {
	if b == nil {
		return
	}
	for _, layer := range b.Layers {
		if layer != nil {
			_ = layer.Reset()
		}
	}
}

// ClearTrainingCache clears the cache of every layer in the branch without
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

// Branch returns the network branch with the given ID.
func (n *Network) Branch(id BranchID) (*Branch, bool) {
	if n == nil {
		return nil, false
	}
	for _, branch := range n.Branches {
		if branch != nil && branch.ID == id {
			return branch, true
		}
	}
	return nil, false
}

// AddBranch adds branch to the Network.
// Parent relationships, rather than slice order, define the network topology.
func (n *Network) AddBranch(branch *Branch) error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidBranch)
	}
	if branch == nil {
		return fmt.Errorf("%w: branch is nil", ErrInvalidBranch)
	}
	if branch.ID == "" || branch.ID == BodyBranchID {
		return fmt.Errorf("%w: invalid branch ID %q", ErrInvalidBranch, branch.ID)
	}
	if branch.Parent == nil {
		return fmt.Errorf("%w: non-body branch %q has no parent", ErrInvalidBranch, branch.ID)
	}
	if _, exists := n.Branch(branch.ID); exists {
		return fmt.Errorf("%w: duplicate branch ID %q", ErrInvalidBranch, branch.ID)
	}
	for _, existing := range n.Branches {
		if existing == branch {
			return fmt.Errorf("%w: branch %q is already part of the network", ErrInvalidBranch, branch.ID)
		}
	}
	if !n.containsBranch(branch.Parent) {
		return fmt.Errorf("%w: parent of branch %q does not belong to the network", ErrInvalidBranch, branch.ID)
	}
	if branch.Layers == nil {
		branch.Layers = make([]Layer, 0)
	}

	n.Branches = append(n.Branches, branch)
	return nil
}

// AddOutputHead associates an output head with branch.
// A branch can have at most one output head.
func (n *Network) AddOutputHead(id OutputHeadID, branch *Branch, options ...OutputHeadOption) error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidOutputHead)
	}
	if id == "" {
		return fmt.Errorf("%w: head ID is empty", ErrInvalidOutputHead)
	}
	if branch == nil {
		return fmt.Errorf("%w: branch is nil", ErrInvalidOutputHead)
	}
	if !n.containsBranch(branch) {
		return fmt.Errorf("%w: branch %q does not belong to the network", ErrInvalidOutputHead, branch.ID)
	}
	if _, exists := n.OutputHeads[id]; exists {
		return fmt.Errorf("%w: duplicate head ID %q", ErrInvalidOutputHead, id)
	}
	for existingID, head := range n.OutputHeads {
		if head != nil && head.Branch == branch {
			return fmt.Errorf("%w: branch %q already has output head %q", ErrInvalidOutputHead, branch.ID, existingID)
		}
	}

	if n.OutputHeads == nil {
		n.OutputHeads = make(map[OutputHeadID]*OutputHead)
	}
	head, err := NewOutputHead(branch, options...)
	if err != nil {
		return err
	}
	n.OutputHeads[id] = head
	return nil
}

func (n *Network) containsBranch(branch *Branch) bool {
	if n == nil || branch == nil {
		return false
	}
	for _, existing := range n.Branches {
		if existing == branch {
			return true
		}
	}
	return false
}

// BranchOutputShape returns the shape produced by the branch.
// If the branch and its ancestors contain no layers, it returns the network input shape.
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
	for current := branch; current != nil; current = current.Parent {
		if len(current.Layers) > 0 {
			return current.Layers[len(current.Layers)-1].OutputShape()
		}
	}
	return n.inputShape.Clone()
}

// orderedBranches returns a deterministic parent-before-child traversal.
// The order of Network.Branches does not determine execution order.
func (n *Network) orderedBranches() []*Branch {
	children := make(map[*Branch][]*Branch, len(n.Branches))
	for _, branch := range n.Branches {
		if branch != nil && branch != n.Body {
			children[branch.Parent] = append(children[branch.Parent], branch)
		}
	}

	ordered := make([]*Branch, 0, len(n.Branches))
	queue := []*Branch{n.Body}
	for len(queue) > 0 {
		branch := queue[0]
		queue = queue[1:]
		ordered = append(ordered, branch)
		queue = append(queue, children[branch]...)
	}
	return ordered
}

// Validate checks branch topology, layer shape compatibility and output-head associations.
func (n *Network) Validate() error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	if err := n.inputShape.validateWithMaxTensorRank(); err != nil {
		return fmt.Errorf("%w: input shape: %v", ErrInvalidNetwork, err)
	}
	if n.Body == nil {
		return fmt.Errorf("%w: body branch is nil", ErrInvalidNetwork)
	}
	if len(n.Branches) == 0 {
		return fmt.Errorf("%w: network has no branches", ErrInvalidNetwork)
	}

	branchIDs := make(map[BranchID]struct{}, len(n.Branches))
	branchPointers := make(map[*Branch]struct{}, len(n.Branches))
	bodyCount := 0

	for index, branch := range n.Branches {
		if branch == nil {
			return fmt.Errorf("%w: branch at index %d is nil", ErrInvalidNetwork, index)
		}
		if _, exists := branchPointers[branch]; exists {
			return fmt.Errorf("%w: branch %q occurs more than once", ErrInvalidNetwork, branch.ID)
		}
		branchPointers[branch] = struct{}{}

		if branch.ID == "" {
			return fmt.Errorf("%w: branch at index %d has an empty ID", ErrInvalidNetwork, index)
		}
		if _, exists := branchIDs[branch.ID]; exists {
			return fmt.Errorf("%w: duplicate branch ID %q", ErrInvalidNetwork, branch.ID)
		}
		branchIDs[branch.ID] = struct{}{}

		if branch == n.Body {
			bodyCount++
			if branch.ID != BodyBranchID {
				return fmt.Errorf("%w: body branch must have ID %q", ErrInvalidNetwork, BodyBranchID)
			}
			if branch.Parent != nil {
				return fmt.Errorf("%w: body branch must not have a parent", ErrInvalidNetwork)
			}
		} else {
			if branch.ID == BodyBranchID {
				return fmt.Errorf("%w: only the body can use branch ID %q", ErrInvalidNetwork, BodyBranchID)
			}
			if branch.Parent == nil {
				return fmt.Errorf("%w: non-body branch %q has no parent", ErrInvalidNetwork, branch.ID)
			}
		}
	}
	if bodyCount != 1 {
		return fmt.Errorf("%w: body must occur exactly once in branches", ErrInvalidNetwork)
	}

	for _, branch := range n.Branches {
		if branch != n.Body && !n.containsBranch(branch.Parent) {
			return fmt.Errorf("%w: parent of branch %q does not belong to the network", ErrInvalidNetwork, branch.ID)
		}
	}

	ordered := n.orderedBranches()
	if len(ordered) != len(n.Branches) {
		return fmt.Errorf("%w: one or more branches are not reachable from the body (possible parent cycle)", ErrInvalidNetwork)
	}

	// Validate layer input shapes in parent-before-child order.
	for _, branch := range ordered {
		expectedInputShape := n.inputShape.Clone()
		if branch.Parent != nil {
			expectedInputShape = n.branchOutputShape(branch.Parent)
		}
		for layerIndex, layer := range branch.Layers {
			if layer == nil {
				return fmt.Errorf("%w: branch %q has nil layer at index %d", ErrInvalidBranch, branch.ID, layerIndex)
			}
			layerInputShape := layer.InputShape()
			if !layerInputShape.Equal(expectedInputShape) {
				return fmt.Errorf(
					"%w: branch %q layer %d input shape mismatch: expected %v, got %v",
					ErrInvalidBranch, branch.ID, layerIndex, expectedInputShape, layerInputShape,
				)
			}
			outputShape := layer.OutputShape()
			if err := outputShape.validateWithMaxTensorRank(); err != nil {
				return fmt.Errorf("%w: branch %q layer %d output shape: %v", ErrInvalidBranch, branch.ID, layerIndex, err)
			}
			expectedInputShape = outputShape
		}
	}

	headsByBranch := make(map[*Branch]OutputHeadID, len(n.OutputHeads))
	for headID, head := range n.OutputHeads {
		if headID == "" {
			return fmt.Errorf("%w: head ID is empty", ErrInvalidNetwork)
		}
		if head == nil {
			return fmt.Errorf("%w: output head %q is nil", ErrInvalidNetwork, headID)
		}
		if !n.containsBranch(head.Branch) {
			return fmt.Errorf("%w: output head %q references a branch outside the network", ErrInvalidOutputHead, headID)
		}
		if previousID, exists := headsByBranch[head.Branch]; exists {
			return fmt.Errorf("%w: branch %q has output heads %q and %q", ErrInvalidOutputHead, head.Branch.ID, previousID, headID)
		}
		headsByBranch[head.Branch] = headID
		if err := head.Validate(); err != nil {
			return fmt.Errorf("output head %q: %w", headID, err)
		}
	}

	return nil
}
