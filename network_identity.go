package neuraljgo

import (
	"fmt"
	"time"
)

// LockModel prevents Network methods that modify trainable parameters from running.
//
// Direct modifications through exported branch, layer, or output-head references
// are not protected by this lock.
func (n *Network) LockModel() {
	if n != nil {
		n.modelLocked = true
	}
}

// ModelLocked reports whether the network is locked against operations that
// modify trainable parameters.
func (n *Network) ModelLocked() bool {
	return n != nil && n.modelLocked
}

// SetIdentity assigns the model identity.
//
// Assigning nil clears the identity and unlocks the network. Assigning an
// identity that differs in ID, Name, Version, Generation, Task, DatasetName,
// or DatasetVersion also unlocks the network. Changes to Description and
// CreatedAt do not unlock it.
//
// The identity is copied so later changes through the caller's pointer
// cannot modify the network identity.
func (n *Network) SetIdentity(identity *IdentityDTO) {
	if n == nil {
		return
	}
	if identity == nil {
		n.identity = nil
		n.modelLocked = false
		return
	}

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
	n.identity = cloneIdentity(identity)
}

// Identity returns a copy of the model identity, or nil when no identity is set.
func (n *Network) Identity() *IdentityDTO {
	if n == nil {
		return nil
	}
	return cloneIdentity(n.identity)
}

// IncrementGeneration increments the identity's training generation and
// unlocks the network so its trainable parameters can be updated.
func (n *Network) IncrementGeneration() error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	if n.identity == nil {
		return fmt.Errorf("%w: model identity is not set", ErrInvalidInput)
	}
	n.identity.Generation++
	n.modelLocked = false
	return nil
}

// SetIdentityCreatedNow sets the identity's CreatedAt field to the current time.
// It does not unlock a locked network.
func (n *Network) SetIdentityCreatedNow() error {
	if n == nil {
		return fmt.Errorf("%w: network is nil", ErrInvalidNetwork)
	}
	if n.identity == nil {
		return fmt.Errorf("%w: model identity is not set", ErrInvalidInput)
	}
	n.identity.CreatedAt = time.Now()
	return nil
}

func cloneIdentity(identity *IdentityDTO) *IdentityDTO {
	if identity == nil {
		return nil
	}
	copy := *identity
	return &copy
}
