package neuraljgo

import (
	"errors"
	"testing"
)

func TestNewNetworkIsHeadlessWithRootBody(t *testing.T) {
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
		t.Fatalf("new network must be headless, got %d heads", len(network.OutputHeads))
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

func TestNetworkAddOutputHeadEnforcesOneHeadPerBranch(t *testing.T) {
	network, err := NewNetwork("heads", NewShape(3))
	if err != nil {
		t.Fatal(err)
	}
	branch := NewBranch("policy-branch", network.Body)
	if err := network.AddBranch(branch); err != nil {
		t.Fatal(err)
	}

	if err := network.AddOutputHead(PolicyHead, branch); err != nil {
		t.Fatal(err)
	}
	if err := network.AddOutputHead(ValueHead, branch); !errors.Is(err, ErrInvalidOutputHead) {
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
		AddOutputHead(PolicyHead, "policy-path")

	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	if len(network.OutputHeads) != 1 {
		t.Fatalf("expected one output head, got %d", len(network.OutputHeads))
	}
	if network.OutputHeads[PolicyHead].Branch.ID != "policy-path" {
		t.Fatalf("output head is associated with the wrong branch")
	}
	if len(network.Branches) != 4 {
		t.Fatalf("expected body and three branches, got %d", len(network.Branches))
	}
}

func TestNetworkModelDTOBranchRoundTrip(t *testing.T) {
	builder := NewBuilder("round-trip", NewShape(3)).
		AddDenseLayer(4, LinearActivation{}).
		AddBranch("policy-path", BodyBranchID).
		AddBranchDenseLayer("policy-path", 2, LinearActivation{}).
		AddOutputHead(PolicyHead, "policy-path").
		WithHeadSoftmaxTransformation(PolicyHead).
		WithHeadLoss(PolicyHead, MSELoss{})

	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}

	restored, err := BuildFromModel(network.ModelDTO())
	if err != nil {
		t.Fatalf("failed to restore model: %v", err)
	}
	if err := restored.Validate(); err != nil {
		t.Fatalf("restored network is invalid: %v", err)
	}
	if len(restored.Branches) != 2 {
		t.Fatalf("expected two branches after restore, got %d", len(restored.Branches))
	}
	if !restored.OutputHeads[PolicyHead].SoftmaxTransformation() {
		t.Fatal("softmax output transformation was not restored")
	}
	if _, ok := restored.OutputHeads[PolicyHead].Loss().(MSELoss); !ok {
		t.Fatal("default output-head loss was not restored")
	}
}

func TestForwardFailureClearsCachesForAllBranches(t *testing.T) {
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

func TestBuildFromModelV1MigratesLegacyHeadsToBranches(t *testing.T) {
	model := &ModelDTO{
		FormatVersion: 1,
		Metadata: &MetadataDTO{
			Signature: "legacy",
		},
		Specification: &SpecificationDTO{
			InputShape: NewShape(3),
			BodyLayers: []*LayerSpecificationDTO{},
			OutputHeads: map[HeadID]*HeadSpecificationDTO{
				PolicyHead: {
					HeadLayers:            []*LayerSpecificationDTO{},
					SoftmaxTransformation: true,
				},
			},
		},
		Parameters: &ParametersDTO{
			BodyLayers: []*LayerParametersDTO{},
			OutputHeads: map[HeadID]*HeadParametersDTO{
				PolicyHead: {
					HeadLayers: []*LayerParametersDTO{},
				},
			},
		},
	}

	network, err := BuildFromModel(model)
	if err != nil {
		t.Fatalf("failed to restore version 1 model: %v", err)
	}
	if len(network.Branches) != 2 {
		t.Fatalf("expected legacy head to become a branch, got %d branches", len(network.Branches))
	}
	head := network.OutputHeads[PolicyHead]
	if head == nil || head.Branch == nil {
		t.Fatal("legacy output head was not associated with a branch")
	}
	if !head.SoftmaxTransformation() {
		t.Fatal("legacy softmax transformation was not restored")
	}
	if err := network.Validate(); err != nil {
		t.Fatalf("migrated network is invalid: %v", err)
	}
}
