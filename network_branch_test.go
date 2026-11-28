package neuraljgo

import (
	"errors"
	"testing"
)

func TestNewNetworkCreatesRootBodyAndNoOutputHeads(t *testing.T) {
	network, err := NewNetwork("headless", NewShape(3))
	if err != nil {
		t.Fatal(err)
	}

	if network.Body == nil {
		t.Fatal("body branch is nil")
	}
	if network.Body.Parent != nil {
		t.Fatal("body branch must not have a parent")
	}
	if network.Body.ID != BodyBranchID {
		t.Fatalf("unexpected body branch ID: %q", network.Body.ID)
	}
	if len(network.Branches) != 1 || network.Branches[0] != network.Body {
		t.Fatalf("expected Branches to contain only Body, got %d branches", len(network.Branches))
	}
	if len(network.OutputHeads) != 0 {
		t.Fatalf("new network must have no output heads, got %d", len(network.OutputHeads))
	}
	if err := network.Validate(); err != nil {
		t.Fatalf("headless network should be valid: %v", err)
	}
}

func TestNetworkValidateAllowsArbitraryBranchSliceOrder(t *testing.T) {
	network, err := NewNetwork("tree", NewShape(3))
	if err != nil {
		t.Fatal(err)
	}

	left := NewBranch("left", network.Body)
	right := NewBranch("right", network.Body)
	leaf := NewBranch("leaf", left)

	// Parent pointers define the topology; Branches slice order is not significant.
	network.Branches = []*Branch{network.Body, leaf, right, left}

	if err := network.Validate(); err != nil {
		t.Fatalf("valid branch tree was rejected: %v", err)
	}

	ordered := network.orderedBranches()
	if len(ordered) != 4 || ordered[0] != network.Body {
		t.Fatalf("unexpected branch traversal: %#v", ordered)
	}
}

func TestNetworkAddOutputHeadEnforcesOneOutputHeadPerBranch(t *testing.T) {
	network, err := NewNetwork("heads", NewShape(3))
	if err != nil {
		t.Fatal(err)
	}
	branch := NewBranch("policy-branch", network.Body)
	if err := network.AddBranch(branch); err != nil {
		t.Fatal(err)
	}

	if err := network.AddOutputHead(PolicyOutputHeadID, branch); err != nil {
		t.Fatal(err)
	}
	if err := network.AddOutputHead(ValueOutputHeadID, branch); !errors.Is(err, ErrInvalidOutputHead) {
		t.Fatalf("expected ErrInvalidOutputHead, got %v", err)
	}
}

func TestNetworkValidateRejectsDisconnectedCycle(t *testing.T) {
	network, err := NewNetwork("cycle", NewShape(3))
	if err != nil {
		t.Fatal(err)
	}
	first := NewBranch("first", network.Body)
	second := NewBranch("second", first)
	if err := network.AddBranch(first); err != nil {
		t.Fatal(err)
	}
	if err := network.AddBranch(second); err != nil {
		t.Fatal(err)
	}

	first.Parent = second
	if err := network.Validate(); !errors.Is(err, ErrInvalidNetwork) {
		t.Fatalf("expected ErrInvalidNetwork, got %v", err)
	}
}

func TestBuilderBuildsHeadlessNetworkWithNestedBranches(t *testing.T) {
	builder := NewBuilder("nested", NewShape(3)).
		AddDenseLayer(4, LinearActivation{}).
		AddBranch("features", BodyBranchID).
		AddBranchDenseLayer("features", 2, ReLUActivation{}).
		AddBranch("auxiliary", BodyBranchID).
		AddBranch("policy-path", "features").
		AddOutputHead(PolicyOutputHeadID, "policy-path", WithLoss(MSELoss{}), WithLossWeight(0.75))

	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	if len(network.OutputHeads) != 1 {
		t.Fatalf("expected one output head, got %d", len(network.OutputHeads))
	}
	head := network.OutputHeads[PolicyOutputHeadID]
	if head.Branch.ID != "policy-path" {
		t.Fatal("output head is associated with the wrong branch")
	}
	if head.LossWeight() != 0.75 {
		t.Fatalf("unexpected output-head loss weight: %v", head.LossWeight())
	}
	if len(network.Branches) != 4 {
		t.Fatalf("expected body and three branches, got %d", len(network.Branches))
	}
}

func TestNetworkModelDTORoundTrip(t *testing.T) {
	builder := NewBuilder("round-trip", NewShape(3)).
		AddDenseLayer(4, LinearActivation{}).
		AddBranch("policy-path", BodyBranchID).
		AddBranchDenseLayer("policy-path", 2, LinearActivation{}).
		AddOutputHead(
			PolicyOutputHeadID,
			"policy-path",
			WithSoftmaxTransformation(),
			WithLoss(SoftmaxCrossEntropyLoss{}),
			WithLossWeight(0.65),
		)

	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}

	model := network.ModelDTO()
	if model.FormatVersion != ModelFormatVersion {
		t.Fatalf("unexpected model format version: %d", model.FormatVersion)
	}
	restored, err := BuildFromModel(model)
	if err != nil {
		t.Fatalf("failed to restore model: %v", err)
	}
	if err := restored.Validate(); err != nil {
		t.Fatalf("restored network is invalid: %v", err)
	}
	if len(restored.Branches) != 2 {
		t.Fatalf("expected two branches after restore, got %d", len(restored.Branches))
	}

	head := restored.OutputHeads[PolicyOutputHeadID]
	if head == nil || !head.SoftmaxTransformation() {
		t.Fatal("softmax output transformation was not restored")
	}
	if _, ok := head.Loss().(SoftmaxCrossEntropyLoss); !ok {
		t.Fatal("output-head loss was not restored")
	}
	if head.LossWeight() != 0.65 {
		t.Fatalf("output-head loss weight was not restored: %v", head.LossWeight())
	}
}

func TestLearnUsesOutputHeadLossWeightsAcrossBranches(t *testing.T) {
	builder := NewBuilder("multi-head", NewShape(2)).
		AddDenseLayer(3, LinearActivation{}).
		AddBranch("policy", BodyBranchID).
		AddBranchDenseLayer("policy", 2, LinearActivation{}).
		AddOutputHead(PolicyOutputHeadID, "policy", WithLoss(MSELoss{}), WithLossWeight(0.5)).
		AddBranch("value", BodyBranchID).
		AddBranchDenseLayer("value", 1, LinearActivation{}).
		AddOutputHead(ValueOutputHeadID, "value", WithLoss(MSELoss{}), WithLossWeight(2))

	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	optimizer, err := NewSGDOptimizer(0.01)
	if err != nil {
		t.Fatal(err)
	}

	input := NewVector([]float64{0.25, -0.5})
	result, err := network.Learn(
		input,
		optimizer,
		NewLearningObjective(PolicyOutputHeadID, NewVector([]float64{1, 0})),
		NewLearningObjective(ValueOutputHeadID, NewVector([]float64{0.25})),
	)
	if err != nil {
		t.Fatalf("learning failed: %v", err)
	}

	if len(result.Predictions) != 2 {
		t.Fatalf("expected two predictions, got %d", len(result.Predictions))
	}
	if len(result.OutputHeadLosses) != 2 {
		t.Fatalf("expected two output-head losses, got %d", len(result.OutputHeadLosses))
	}
	expectedTotal := 0.5*result.OutputHeadLosses[PolicyOutputHeadID] +
		2*result.OutputHeadLosses[ValueOutputHeadID]
	if result.TotalLoss != expectedTotal {
		t.Fatalf("unexpected weighted total loss: got %v, want %v", result.TotalLoss, expectedTotal)
	}
}

func TestOutputHeadCanBeAttachedToBodyBranch(t *testing.T) {
	builder := NewBuilder("body-output", NewShape(2)).
		AddDenseLayer(1, LinearActivation{}).
		AddOutputHead(DefaultOutputHeadID, BodyBranchID, WithLoss(MSELoss{}))

	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	if network.OutputHeads[DefaultOutputHeadID].Branch != network.Body {
		t.Fatal("output head was not attached to the body branch")
	}
}

func TestForwardFailureClearsCachesAcrossBranches(t *testing.T) {
	network, err := NewNetwork("cache-clear", NewShape(3))
	if err != nil {
		t.Fatal(err)
	}

	first, err := NewDenseLayer(3, 4, LinearActivation{})
	if err != nil {
		t.Fatal(err)
	}
	second, err := NewDenseLayer(4, 2, LinearActivation{})
	if err != nil {
		t.Fatal(err)
	}
	network.Body.Layers = append(network.Body.Layers, first)
	child := NewBranch("child", network.Body)
	child.Layers = append(child.Layers, second)
	if err := network.AddBranch(child); err != nil {
		t.Fatal(err)
	}

	input := NewVector([]float64{1, 2, 3})
	if _, err := first.Forward(input, true); err != nil {
		t.Fatal(err)
	}
	if _, err := second.Forward(NewVector([]float64{1, 2, 3, 4}), true); err != nil {
		t.Fatal(err)
	}

	// Corrupt the child layer's parameters so that execution fails after
	// the body layer has populated its cache.
	second.weights.data = nil
	if _, _, err := network.forward(input, true); err == nil {
		t.Fatal("expected forward to fail")
	}
	if first.TrainingCache() != nil {
		t.Fatal("body layer retained a partial training cache after forward failure")
	}
	if second.TrainingCache() != nil {
		t.Fatal("failing branch layer retained a training cache after forward failure")
	}
}
