package neuraljgo

import (
	"fmt"
)

// Network represents a neural network composed of branches organized
// as a single rooted tree, forming a restricted directed acyclic graph (DAG).
// Each branch contains a sequence of layers. Terminal branches constitute the network outputs.
//
// Network can be locked based on its identity to prevent its methods
// from modifying trainable parameters.
type Network struct {
	// Optional metadata identifying and describing a model.
	identity *ModelIdentityDTO

	// topologyRoot anchors the network branch topology.
	// All registered branches are reachable from it by following their successor relationships.
	topologyRoot *Branch

	modelLocked bool
}

// NewNetwork creates an empty network without identity and no branches.
// At least one input branch must be registered before the network can be used.
func NewNetwork() *Network {
	return &Network{}
}

// InputShape returns the shape of tensors accepted as network input.
// It is inferred from the root branch input.
// It returns error if root branch has no layers.
func (n *Network) InputShape() (Shape, error) {
	return n.topologyRoot.InputShape()
}

// ClearTrainingCache removes data retained for backward propagation without changing parameters.
func (n *Network) clearTrainingCache() {
	for _, branch := range n.Branches() {
		branch.clearTrainingCache()
	}
}

// Reset reinitializes trainable parameters and clears training caches.
// It returns an error if the model is locked.
func (n *Network) Reset() error {
	if n.modelLocked {
		return fmt.Errorf("network reset: model is locked")
	}

	n.clearTrainingCache()

	for _, branch := range n.Branches() {
		if err := branch.reset(); err != nil {
			return err
		}
	}

	return nil
}

func (n *Network) ModelDTO() *ModelDTO {
	var identity *ModelIdentityDTO
	if n.identity != nil {
		identityCopy := *n.identity
		identity = &identityCopy
	}

	branches := n.Branches()

	model := &ModelDTO{
		FormatVersion: ModelFormatVersion,
		Identity:      identity,
		Specification: &ModelSpecificationDTO{
			Branches: make([]*ModelBranchSpecificationDTO, 0, len(branches)),
		},
		Parameters: &ModelParametersDTO{
			Branches: make([]*ModelBranchParametersDTO, 0, len(branches)),
		},
	}

	for _, branch := range branches {
		branchSpec := &ModelBranchSpecificationDTO{
			ID:     branch.id,
			Layers: make([]*ModelLayerSpecificationDTO, 0, len(branch.layers)),
		}

		if branch.predecessor != nil {
			branchSpec.PredecessorID = branch.predecessor.id
		}

		if branch.outputTransformation != nil {
			branchSpec.OutputTransformation = *branch.outputTransformation.ModelDTO()
		}

		branchParams := &ModelBranchParametersDTO{
			ID:     branch.id,
			Layers: make([]*ModelLayerParametersDTO, 0, len(branch.layers)),
		}

		for _, layer := range branch.layers {
			branchSpec.Layers = append(branchSpec.Layers, layer.Specification())
			branchParams.Layers = append(branchParams.Layers, layer.Parameters())
		}

		model.Specification.Branches = append(model.Specification.Branches, branchSpec)
		model.Parameters.Branches = append(model.Parameters.Branches, branchParams)
	}

	return model
}
