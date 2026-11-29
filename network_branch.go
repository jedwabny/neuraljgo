package neuraljgo

import "fmt"

// BranchID uniquely identifies a branch within a Network.
type BranchID string

// BodyBranchID identifies the root branch of a Network.
const BodyBranchID BranchID = "body"

// Branch is a sequential processing path within a Network.
// A non-root branch receives its input from Parent; the body receives network input.
type Branch struct {
	ID       BranchID
	Parent   *Branch
	Children []*Branch
	Layers   []Layer
}

// NewBranch creates a detached branch with the given ID.
// Register it with its parent using parent.AddChild.
func NewBranch(id BranchID) *Branch {
	return &Branch{ID: id, Layers: make([]Layer, 0, 10)}
}

// AddChild registers child as a direct descendant of b and sets child's Parent.
// A branch can have only one parent. Use Network.Validate to check network-wide
// branch ID uniqueness and layer compatibility after constructing the topology.
func (b *Branch) AddChild(child *Branch) error {
	if b == nil {
		return fmt.Errorf("%w: parent branch is nil", ErrInvalidBranch)
	}
	if child == nil {
		return fmt.Errorf("%w: child branch is nil", ErrInvalidBranch)
	}
	if child == b {
		return fmt.Errorf("%w: a branch cannot be its own child", ErrInvalidBranch)
	}
	if child.ID == "" || child.ID == BodyBranchID {
		return fmt.Errorf("%w: invalid child branch ID %q", ErrInvalidBranch, child.ID)
	}
	if child.Parent != nil {
		return fmt.Errorf("%w: branch %q already has a parent", ErrInvalidBranch, child.ID)
	}
	for _, existing := range b.Children {
		if existing == child {
			return fmt.Errorf("%w: branch %q is already a child of %q", ErrInvalidBranch, child.ID, b.ID)
		}
	}
	if child.containsDescendant(b) {
		return fmt.Errorf("%w: adding branch %q below %q would create a cycle", ErrInvalidBranch, child.ID, b.ID)
	}
	child.Parent = b
	b.Children = append(b.Children, child)
	return nil
}

func (b *Branch) containsDescendant(target *Branch) bool {
	if b == nil || target == nil {
		return false
	}
	visited := make(map[*Branch]struct{})
	queue := []*Branch{b}
	for len(queue) > 0 {
		current := queue[0]
		queue = queue[1:]
		if current == nil {
			continue
		}
		if current == target {
			return true
		}
		if _, exists := visited[current]; exists {
			continue
		}
		visited[current] = struct{}{}
		queue = append(queue, current.Children...)
	}
	return false
}

// RemoveChild detaches child from b and makes it a root branch.
// It does not recursively remove or modify the child's descendants.
func (b *Branch) RemoveChild(child *Branch) error {
	if b == nil || child == nil {
		return fmt.Errorf("%w: parent and child branches must not be nil", ErrInvalidBranch)
	}
	for i, existing := range b.Children {
		if existing != child {
			continue
		}
		if child.Parent != b {
			return fmt.Errorf("%w: parent-child relationship for branch %q is inconsistent", ErrInvalidBranch, child.ID)
		}
		b.Children = append(b.Children[:i], b.Children[i+1:]...)
		child.Parent = nil
		return nil
	}
	return fmt.Errorf("%w: branch %q is not a child of %q", ErrInvalidBranch, child.ID, b.ID)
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

// Branch returns the network branch with the given ID.
func (n *Network) Branch(id BranchID) (*Branch, bool) {
	if n == nil || n.Body == nil {
		return nil, false
	}
	for _, branch := range n.orderedBranches() {
		if branch.ID == id {
			return branch, true
		}
	}
	return nil, false
}

// AddOutputHead associates an output head with branch.
// A branch can have at most one output head.
func (n *Network) AddOutputHead(id OutputHeadID, branch *Branch, options ...OutputHeadOption) error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidOutputHead)
	}
	if id == "" {
		return fmt.Errorf("%w: output head ID is empty", ErrInvalidOutputHead)
	}
	if branch == nil {
		return fmt.Errorf("%w: branch is nil", ErrInvalidOutputHead)
	}
	if !n.containsBranch(branch) {
		return fmt.Errorf("%w: branch %q does not belong to the network", ErrInvalidOutputHead, branch.ID)
	}
	if _, exists := n.OutputHeads[id]; exists {
		return fmt.Errorf("%w: duplicate output head ID %q", ErrInvalidOutputHead, id)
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
	if n == nil || branch == nil || n.Body == nil {
		return false
	}
	for _, existing := range n.orderedBranches() {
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
// Child order is the order in which children were registered with AddChild.
func (n *Network) orderedBranches() []*Branch {
	if n == nil || n.Body == nil {
		return nil
	}
	ordered := make([]*Branch, 0)
	visited := make(map[*Branch]struct{})
	queue := []*Branch{n.Body}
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
		queue = append(queue, branch.Children...)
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
	if n.Body.ID != BodyBranchID {
		return fmt.Errorf("%w: body branch must have ID %q", ErrInvalidNetwork, BodyBranchID)
	}
	if n.Body.Parent != nil {
		return fmt.Errorf("%w: body branch must not have a parent", ErrInvalidNetwork)
	}

	branchIDs := make(map[BranchID]*Branch)
	visited := make(map[*Branch]struct{})
	active := make(map[*Branch]struct{})
	var visit func(branch *Branch, expectedParent *Branch) error
	visit = func(branch *Branch, expectedParent *Branch) error {
		if branch == nil {
			return fmt.Errorf("%w: child branch is nil", ErrInvalidNetwork)
		}
		if _, exists := active[branch]; exists {
			return fmt.Errorf("%w: cycle detected at branch %q", ErrInvalidNetwork, branch.ID)
		}
		if _, exists := visited[branch]; exists {
			return fmt.Errorf("%w: branch %q is registered more than once", ErrInvalidNetwork, branch.ID)
		}
		if branch.Parent != expectedParent {
			return fmt.Errorf("%w: parent reference of branch %q does not match its registration", ErrInvalidNetwork, branch.ID)
		}
		if branch.ID == "" {
			return fmt.Errorf("%w: branch has an empty ID", ErrInvalidNetwork)
		}
		if previous, exists := branchIDs[branch.ID]; exists {
			return fmt.Errorf("%w: duplicate branch ID %q (branches %p and %p)", ErrInvalidNetwork, branch.ID, previous, branch)
		}
		if branch != n.Body && branch.ID == BodyBranchID {
			return fmt.Errorf("%w: only the body can use branch ID %q", ErrInvalidNetwork, BodyBranchID)
		}

		branchIDs[branch.ID] = branch
		active[branch] = struct{}{}

		expectedInputShape := n.inputShape.Clone()
		if branch.Parent != nil {
			expectedInputShape = n.branchOutputShape(branch.Parent)
		}
		for layerIndex, layer := range branch.Layers {
			if layer == nil {
				return fmt.Errorf("%w: branch %q has nil layer at index %d", ErrInvalidBranch, branch.ID, layerIndex)
			}
			if !layer.InputShape().Equal(expectedInputShape) {
				return fmt.Errorf("%w: branch %q layer %d input shape mismatch: expected %v, got %v",
					ErrInvalidBranch, branch.ID, layerIndex, expectedInputShape, layer.InputShape())
			}
			outputShape := layer.OutputShape()
			if err := outputShape.validateWithMaxTensorRank(); err != nil {
				return fmt.Errorf("%w: branch %q layer %d output shape: %v", ErrInvalidBranch, branch.ID, layerIndex, err)
			}
			expectedInputShape = outputShape
		}

		childSet := make(map[*Branch]struct{}, len(branch.Children))
		for _, child := range branch.Children {
			if child == nil {
				return fmt.Errorf("%w: branch %q contains a nil child", ErrInvalidNetwork, branch.ID)
			}
			if _, duplicate := childSet[child]; duplicate {
				return fmt.Errorf("%w: branch %q contains child %q more than once", ErrInvalidNetwork, branch.ID, child.ID)
			}
			childSet[child] = struct{}{}
			if err := visit(child, branch); err != nil {
				return err
			}
		}

		delete(active, branch)
		visited[branch] = struct{}{}
		return nil
	}
	if err := visit(n.Body, nil); err != nil {
		return err
	}

	headsByBranch := make(map[*Branch]OutputHeadID, len(n.OutputHeads))
	for headID, head := range n.OutputHeads {
		if headID == "" {
			return fmt.Errorf("%w: output head ID is empty", ErrInvalidNetwork)
		}
		if err := head.Validate(); err != nil {
			return fmt.Errorf("output head %q: %w", headID, err)
		}
		if _, exists := visited[head.Branch]; !exists {
			return fmt.Errorf("%w: output head %q references a branch outside the network", ErrInvalidOutputHead, headID)
		}
		if previousID, exists := headsByBranch[head.Branch]; exists {
			return fmt.Errorf("%w: branch %q has output heads %q and %q", ErrInvalidOutputHead, head.Branch.ID, previousID, headID)
		}
		headsByBranch[head.Branch] = headID
	}
	return nil
}
