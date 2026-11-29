package neuraljgo

import (
	"errors"
	"testing"
	"time"
)

func TestNewNetworkCreatesRootBodyAndNoOutputHeads(t *testing.T) {
	network, err := NewNetwork(NewShape(3))
	if err != nil { t.Fatal(err) }
	if network.Body == nil || network.Body.Parent != nil || network.Body.ID != BodyBranchID {
		t.Fatal("network body is not a valid root branch")
	}
	if len(network.Body.Children) != 0 || len(network.OutputHeads) != 0 {
		t.Fatal("new network should have no child branches or output heads")
	}
	if err := network.Validate(); err != nil { t.Fatalf("headless network should be valid: %v", err) }
}

func TestBranchesAreRegisteredThroughTheirParent(t *testing.T) {
	network, err := NewNetwork(NewShape(3))
	if err != nil { t.Fatal(err) }

	left, right, leaf := NewBranch("left"), NewBranch("right"), NewBranch("leaf")
	if err := network.Body.AddChild(left); err != nil { t.Fatal(err) }
	if err := network.Body.AddChild(right); err != nil { t.Fatal(err) }
	if err := left.AddChild(leaf); err != nil { t.Fatal(err) }

	if left.Parent != network.Body || right.Parent != network.Body || leaf.Parent != left {
		t.Fatal("AddChild did not establish parent references")
	}
	if len(network.Body.Children) != 2 || network.Body.Children[0] != left || network.Body.Children[1] != right {
		t.Fatal("AddChild did not register children on their parent")
	}
	if err := network.Validate(); err != nil { t.Fatalf("valid branch tree was rejected: %v", err) }
	ordered := network.orderedBranches()
	if len(ordered) != 4 || ordered[0] != network.Body {
		t.Fatalf("unexpected branch traversal: %#v", ordered)
	}
	if found, ok := network.Branch("leaf"); !ok || found != leaf {
		t.Fatal("Network.Branch did not traverse child relationships")
	}
}

func TestBranchAddChildRejectsSecondParentAndCycles(t *testing.T) {
	root := NewBranch(BodyBranchID)
	firstParent, secondParent, child := NewBranch("first-parent"), NewBranch("second-parent"), NewBranch("child")
	if err := root.AddChild(firstParent); err != nil { t.Fatal(err) }
	if err := root.AddChild(secondParent); err != nil { t.Fatal(err) }
	if err := firstParent.AddChild(child); err != nil { t.Fatal(err) }
	if err := secondParent.AddChild(child); !errors.Is(err, ErrInvalidBranch) {
		t.Fatalf("expected ErrInvalidBranch for second parent, got %v", err)
	}
	if err := child.AddChild(root); !errors.Is(err, ErrInvalidBranch) {
		t.Fatalf("expected ErrInvalidBranch for cycle, got %v", err)
	}
}

func TestNetworkValidateRejectsInconsistentParentChildLinks(t *testing.T) {
	network, err := NewNetwork(NewShape(3))
	if err != nil { t.Fatal(err) }
	child := NewBranch("child")
	if err := network.Body.AddChild(child); err != nil { t.Fatal(err) }
	child.Parent = nil
	if err := network.Validate(); !errors.Is(err, ErrInvalidNetwork) {
		t.Fatalf("expected ErrInvalidNetwork, got %v", err)
	}
}

func TestNetworkAddOutputHeadEnforcesOneOutputHeadPerBranch(t *testing.T) {
	network, err := NewNetwork(NewShape(3))
	if err != nil { t.Fatal(err) }
	branch := NewBranch("policy-branch")
	if err := network.Body.AddChild(branch); err != nil { t.Fatal(err) }
	if err := network.AddOutputHead(PolicyOutputHeadID, branch); err != nil { t.Fatal(err) }
	if err := network.AddOutputHead(ValueOutputHeadID, branch); !errors.Is(err, ErrInvalidOutputHead) {
		t.Fatalf("expected ErrInvalidOutputHead, got %v", err)
	}
}

func TestBuilderBuildsHeadlessNetworkWithNestedBranches(t *testing.T) {
	builder := NewBuilder(NewShape(3)).
		AddDenseLayer(4, LinearActivation{}).
		AddBranch("features", BodyBranchID).
		AddBranchDenseLayer("features", 2, ReLUActivation{}).
		AddBranch("auxiliary", BodyBranchID).
		AddBranch("policy-path", "features").
		AddOutputHead(PolicyOutputHeadID, "policy-path", WithLoss(MSELoss{}), WithLossWeight(0.75))

	network, err := builder.Build()
	if err != nil { t.Fatal(err) }
	if len(network.OutputHeads) != 1 { t.Fatalf("expected one output head, got %d", len(network.OutputHeads)) }
	head := network.OutputHeads[PolicyOutputHeadID]
	if head.Branch.ID != "policy-path" { t.Fatal("output head is associated with the wrong branch") }
	if head.LossWeight() != 0.75 { t.Fatalf("unexpected output-head loss weight: %v", head.LossWeight()) }
	if len(network.orderedBranches()) != 4 { t.Fatalf("expected body and three branches, got %d", len(network.orderedBranches())) }
}

func TestNetworkModelDTORoundTrip(t *testing.T) {
	builder := NewBuilder(NewShape(3)).
		AddDenseLayer(4, LinearActivation{}).
		AddBranch("policy-path", BodyBranchID).
		AddBranchDenseLayer("policy-path", 2, LinearActivation{}).
		AddOutputHead(PolicyOutputHeadID, "policy-path",
			WithSoftmaxTransformation(),
			WithLoss(SoftmaxCrossEntropyLoss{}),
			WithLossWeight(0.65))

	network, err := builder.Build()
	if err != nil { t.Fatal(err) }
	model := network.ModelDTO()
	if model.FormatVersion != ModelFormatVersion { t.Fatalf("unexpected model format version: %d", model.FormatVersion) }
	restored, err := BuildFromModel(model)
	if err != nil { t.Fatalf("failed to restore model: %v", err) }
	if err := restored.Validate(); err != nil { t.Fatalf("restored network is invalid: %v", err) }
	if len(restored.orderedBranches()) != 2 { t.Fatalf("expected two branches after restore, got %d", len(restored.orderedBranches())) }
	head := restored.OutputHeads[PolicyOutputHeadID]
	if head == nil || !head.SoftmaxTransformation() { t.Fatal("softmax output transformation was not restored") }
	if _, ok := head.Loss().(SoftmaxCrossEntropyLoss); !ok { t.Fatal("output-head loss was not restored") }
	if head.LossWeight() != 0.65 { t.Fatalf("output-head loss weight was not restored: %v", head.LossWeight()) }
}

func TestLearnUsesOutputHeadLossWeightsAcrossBranches(t *testing.T) {
	builder := NewBuilder(NewShape(2)).
		AddDenseLayer(3, LinearActivation{}).
		AddBranch("policy", BodyBranchID).
		AddBranchDenseLayer("policy", 2, LinearActivation{}).
		AddOutputHead(PolicyOutputHeadID, "policy", WithLoss(MSELoss{}), WithLossWeight(0.5)).
		AddBranch("value", BodyBranchID).
		AddBranchDenseLayer("value", 1, LinearActivation{}).
		AddOutputHead(ValueOutputHeadID, "value", WithLoss(MSELoss{}), WithLossWeight(2))
	network, err := builder.Build()
	if err != nil { t.Fatal(err) }
	optimizer, err := NewSGDOptimizer(0.01)
	if err != nil { t.Fatal(err) }
	result, err := network.Learn(
		NewVector([]float64{0.25, -0.5}),
		optimizer,
		NewLearningObjective(PolicyOutputHeadID, NewVector([]float64{1, 0})),
		NewLearningObjective(ValueOutputHeadID, NewVector([]float64{0.25})),
	)
	if err != nil { t.Fatalf("learning failed: %v", err) }
	if len(result.Predictions) != 2 || len(result.OutputHeadLosses) != 2 {
		t.Fatalf("expected two predictions and losses, got %d predictions and %d losses", len(result.Predictions), len(result.OutputHeadLosses))
	}
	expectedTotal := 0.5*result.OutputHeadLosses[PolicyOutputHeadID] + 2*result.OutputHeadLosses[ValueOutputHeadID]
	if result.TotalLoss != expectedTotal { t.Fatalf("unexpected weighted total loss: got %v, want %v", result.TotalLoss, expectedTotal) }
}

func TestOutputHeadCanBeAttachedToBodyBranch(t *testing.T) {
	builder := NewBuilder(NewShape(2)).
		AddDenseLayer(1, LinearActivation{}).
		AddOutputHead(DefaultOutputHeadID, BodyBranchID, WithLoss(MSELoss{}))
	network, err := builder.Build()
	if err != nil { t.Fatal(err) }
	if network.OutputHeads[DefaultOutputHeadID].Branch != network.Body {
		t.Fatal("output head was not attached to the body branch")
	}
}

func TestForwardFailureClearsCachesAcrossBranches(t *testing.T) {
	network, err := NewNetwork(NewShape(3))
	if err != nil { t.Fatal(err) }
	first, err := NewDenseLayer(3, 4, LinearActivation{})
	if err != nil { t.Fatal(err) }
	second, err := NewDenseLayer(4, 2, LinearActivation{})
	if err != nil { t.Fatal(err) }
	network.Body.Layers = append(network.Body.Layers, first)
	child := NewBranch("child")
	child.Layers = append(child.Layers, second)
	if err := network.Body.AddChild(child); err != nil { t.Fatal(err) }
	input := NewVector([]float64{1, 2, 3})
	if _, err := first.Forward(input, true); err != nil { t.Fatal(err) }
	if _, err := second.Forward(NewVector([]float64{1, 2, 3, 4}), true); err != nil { t.Fatal(err) }
	second.weights.data = nil
	if _, _, err := network.forward(input, true); err == nil { t.Fatal("expected forward to fail") }
	if first.TrainingCache() != nil { t.Fatal("body layer retained a partial training cache after forward failure") }
	if second.TrainingCache() != nil { t.Fatal("failing branch layer retained a training cache after forward failure") }
}


func TestModelIdentityIsCopiedAndSelectiveChangesUnlock(t *testing.T) {
	network, err := NewNetwork(NewShape(3))
	if err != nil {
		t.Fatal(err)
	}

	identity := &IdentityDTO{
		ID:             "model-001",
		Name:           "Letters",
		Description:    "Initial description",
		Version:        "1.0.0",
		Generation:     3,
		Task:           "classification",
		DatasetName:    "EMNIST",
		DatasetVersion: "letters-v1",
	}
	network.SetIdentity(identity)
	identity.ID = "mutated-outside"

	if got := network.Identity().ID; got != "model-001" {
		t.Fatalf("identity was not copied on assignment: got %q", got)
	}

	network.LockModel()
	copy := network.Identity()
	copy.Description = "Updated description"
	network.SetIdentity(copy)
	if !network.ModelLocked() {
		t.Fatal("changing only Description should not unlock the network")
	}

	if err := network.SetIdentityCreatedNow(); err != nil {
		t.Fatal(err)
	}
	if !network.ModelLocked() {
		t.Fatal("updating CreatedAt should not unlock the network")
	}

	copy = network.Identity()
	copy.Generation++
	network.SetIdentity(copy)
	if network.ModelLocked() {
		t.Fatal("changing Generation should unlock the network")
	}
	if got := network.Identity().Generation; got != 4 {
		t.Fatalf("unexpected model generation: got %d, want 4", got)
	}
}

func TestIncrementGenerationUnlocksModel(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	if err := network.IncrementGeneration(); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("expected ErrInvalidInput when identity is missing, got %v", err)
	}

	network.SetIdentity(&IdentityDTO{ID: "model", Generation: 7})
	network.LockModel()
	if err := network.IncrementGeneration(); err != nil {
		t.Fatal(err)
	}
	if network.ModelLocked() {
		t.Fatal("IncrementGeneration should unlock the network")
	}
	if got := network.Identity().Generation; got != 8 {
		t.Fatalf("unexpected generation: got %d, want 8", got)
	}
}

func TestSetIdentityNilClearsIdentityAndUnlocks(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	network.SetIdentity(&IdentityDTO{ID: "model"})
	network.LockModel()

	network.SetIdentity(nil)
	if network.Identity() != nil {
		t.Fatal("identity should be nil after SetIdentity(nil)")
	}
	if network.ModelLocked() {
		t.Fatal("clearing identity should unlock the network")
	}
}

func TestLockedNetworkAllowsPredictionButRejectsLearningAndReset(t *testing.T) {
	builder := NewBuilder(NewShape(2)).
		AddDenseLayer(2, LinearActivation{}).
		AddOutputHead(DefaultOutputHeadID, BodyBranchID, WithLoss(MSELoss{}))
	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}

	network.SetIdentity(&IdentityDTO{ID: "loaded-model"})
	network.LockModel()

	if _, err := network.Predict(NewVector([]float64{0.1, 0.2})); err != nil {
		t.Fatalf("prediction should remain available on a locked model: %v", err)
	}
	if err := network.Reset(); !errors.Is(err, ErrModelLocked) {
		t.Fatalf("expected ErrModelLocked from Reset, got %v", err)
	}

	optimizer, err := NewSGDOptimizer(0.01)
	if err != nil {
		t.Fatal(err)
	}
	_, err = network.Learn(
		NewVector([]float64{0.1, 0.2}),
		optimizer,
		NewLearningObjective(DefaultOutputHeadID, NewVector([]float64{0, 1})),
	)
	if !errors.Is(err, ErrModelLocked) {
		t.Fatalf("expected ErrModelLocked from Learn, got %v", err)
	}
}

func TestModelIdentityRoundTripLocksRestoredNetwork(t *testing.T) {
	builder := NewBuilder(NewShape(2)).
		AddDenseLayer(2, LinearActivation{}).
		AddOutputHead(DefaultOutputHeadID, BodyBranchID, WithLoss(MSELoss{}))
	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}

	identity := &IdentityDTO{
		ID:         "letters-model",
		Name:       "Letters classifier",
		Version:    "1.2.0",
		Generation: 5,
		CreatedAt:  time.Date(2026, 11, 29, 10, 0, 0, 0, time.UTC),
	}
	network.SetIdentity(identity)

	model := network.ModelDTO()
	if model.Identity == nil || model.Identity.ID != identity.ID {
		t.Fatal("model DTO did not preserve the model identity")
	}

	restored, err := BuildFromModel(model)
	if err != nil {
		t.Fatalf("failed to restore model: %v", err)
	}
	if !restored.ModelLocked() {
		t.Fatal("network restored with an identity should be locked")
	}
	got := restored.Identity()
	if got == nil || got.ID != identity.ID || !got.CreatedAt.Equal(identity.CreatedAt) {
		t.Fatal("restored model identity does not match the serialized identity")
	}
	if err := restored.Reset(); !errors.Is(err, ErrModelLocked) {
		t.Fatalf("expected restored network Reset to fail with ErrModelLocked, got %v", err)
	}

	restored.SetIdentity(nil)
	if restored.ModelLocked() {
		t.Fatal("clearing restored identity should unlock the network")
	}
	if err := restored.Reset(); err != nil {
		t.Fatalf("Reset should succeed after clearing identity: %v", err)
	}
}
