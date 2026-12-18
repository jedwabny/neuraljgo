package neuraljgo

import (
	"fmt"
	"time"
)

// SetIdentity assigns model identity.
//
// Assigning nil clears the identity and unlocks the model. Assigning
// a different identity also unlocks the model, allowing further
// modifications to trainable parameters.
//
// An identity is considered different when any of the following attributes differ:
// ID, Name, Version, Generation, Task, DatasetName, or DatasetVersion.
// Changes to other attributes do not unlock the model.
func (n *Network) SetIdentity(identity *ModelIdentityDTO) {
	if identity == nil {
		n.identity = nil
		n.modelLocked = false
		return
	}

	// Selective identity comparison
	identityChanged := n.identity == nil ||
		identity.ID != n.identity.ID ||
		identity.Name != n.identity.Name ||
		identity.Version != n.identity.Version ||
		identity.Generation != n.identity.Generation ||
		identity.Task != n.identity.Task ||
		identity.DatasetName != n.identity.DatasetName ||
		identity.DatasetVersion != n.identity.DatasetVersion

	if identityChanged {
		n.modelLocked = false
	}

	// Copy the identity to prevent changes through the caller's pointer.
	identityCopy := *identity
	n.identity = &identityCopy
}

// Identity returns a copy of the model identity, or nil when no identity is set.
func (n *Network) Identity() *ModelIdentityDTO {
	if n.identity == nil {
		return nil
	}

	identityCopy := *n.identity
	return &identityCopy
}

// IncrementGeneration increments the identity's training generation and
// unlocks the network so its trainable parameters can be updated.
func (n *Network) IncrementGeneration() error {
	if n.identity == nil {
		return fmt.Errorf("increment generation failed: identity is not set")
	}

	n.identity.Generation++
	n.modelLocked = false

	return nil
}

// SetIdentityCreatedNow sets the identity's CreatedAt field to the current time.
// It does not unlock a locked network.
func (n *Network) SetIdentityCreatedNow() error {
	if n.identity == nil {
		return fmt.Errorf("setting model creation time failed: identity is not set")
	}

	n.identity.CreatedAt = time.Now()

	return nil
}

// LockModel prevents Network methods that modify trainable parameters from running.
//
// Direct modifications through exported branch and layer references are not
// protected by this lock.
func (n *Network) LockModel() {
	n.modelLocked = true
}

// ModelLocked reports whether the network is locked against operations that
// modify trainable parameters.
func (n *Network) ModelLocked() bool {
	return n.modelLocked
}
