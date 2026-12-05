package neuraljgo

import (
	"errors"
	"math"
	"testing"
	"time"
)

func mustDense(t *testing.T, inputSize, outputSize int) *DenseLayer {
	t.Helper()
	layer, err := NewDenseLayer(inputSize, outputSize, LinearActivation{})
	if err != nil {
		t.Fatal(err)
	}
	return layer
}

func TestNetworkSupportsMultipleInputBranchesAndDerivedOutputs(t *testing.T) {
	network, err := NewNetwork(NewShape(3))
	if err != nil {
		t.Fatal(err)
	}

	first := NewBranch("first")
	second := NewBranch("second")
	first.Layers = append(first.Layers, mustDense(t, 3, 4))
	second.Layers = append(second.Layers, mustDense(t, 3, 2))

	if err := network.AddInputBranch(first); err != nil {
		t.Fatal(err)
	}
	if err := network.AddInputBranch(second); err != nil {
		t.Fatal(err)
	}

	leaf := NewBranch("leaf")
	leaf.Layers = append(leaf.Layers, mustDense(t, 4, 2))
	if err := network.AddSuccessorBranch(first, leaf); err != nil {
		t.Fatal(err)
	}

	if err := network.Validate(); err != nil {
		t.Fatalf("valid multi-input branch topology was rejected: %v", err)
	}

	inputs := network.InputBranches()
	if len(inputs) != 2 || inputs[0] != first || inputs[1] != second {
		t.Fatalf("unexpected input branches: %#v", inputs)
	}

	outputs := network.OutputBranches()
	if len(outputs) != 2 || outputs[0] != second || outputs[1] != leaf {
		t.Fatalf("unexpected terminal output branches: %#v", outputs)
	}

	// Output branches are derived from successors, not held in a separate registry.
	anotherLeaf := NewBranch("another-leaf")
	anotherLeaf.Layers = append(anotherLeaf.Layers, mustDense(t, 4, 1))
	if err := network.AddSuccessorBranch(first, anotherLeaf); err != nil {
		t.Fatal(err)
	}
	outputs = network.OutputBranches()
	if len(outputs) != 3 || outputs[0] != second || outputs[1] != leaf || outputs[2] != anotherLeaf {
		t.Fatalf("unexpected output branches after adding a successor: %#v", outputs)
	}

	if err := network.Reset(); err != nil {
		t.Fatal(err)
	}
	predictions, err := network.Predict(NewVector([]float64{0.1, 0.2, 0.3}))
	if err != nil {
		t.Fatal(err)
	}
	if len(predictions) != 3 {
		t.Fatalf("Predict returned %d outputs, want 3", len(predictions))
	}
	if _, exists := predictions[first.ID]; exists {
		t.Fatal("Predict must not expose an intermediate branch")
	}
	if predictions[second.ID] == nil || predictions[leaf.ID] == nil || predictions[anotherLeaf.ID] == nil {
		t.Fatal("Predict did not return every terminal branch")
	}
}

func TestBranchRelationshipsAreReadOnlyAndNetworkOwned(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}

	root := NewBranch("root")
	child := NewBranch("child")
	if err := network.AddInputBranch(root); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(root, child); err != nil {
		t.Fatal(err)
	}

	successors := root.Successors()
	successors[0] = nil
	if root.Successors()[0] != child {
		t.Fatal("mutating the returned successor slice changed the branch topology")
	}

	predecessors := child.Predecessors()
	predecessors[0] = nil
	if child.Predecessors()[0] != root {
		t.Fatal("mutating the returned predecessor slice changed the branch topology")
	}

	otherNetwork, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	if err := otherNetwork.AddInputBranch(root); !errors.Is(err, ErrInvalidBranch) {
		t.Fatalf("expected ErrInvalidBranch when reusing an owned branch, got %v", err)
	}
}

func TestNetworkRejectsSecondPredecessor(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	first, second, child := NewBranch("first"), NewBranch("second"), NewBranch("child")
	if err := network.AddInputBranch(first); err != nil {
		t.Fatal(err)
	}
	if err := network.AddInputBranch(second); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(first, child); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(second, child); !errors.Is(err, ErrInvalidBranch) {
		t.Fatalf("expected ErrInvalidBranch for a second predecessor, got %v", err)
	}
}

func TestNetworkCanRemoveAndReattachSubgraphs(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	root := NewBranch("root")
	child := NewBranch("child")
	grandchild := NewBranch("grandchild")
	if err := network.AddInputBranch(root); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(root, child); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(child, grandchild); err != nil {
		t.Fatal(err)
	}

	if err := network.RemoveSuccessorBranch(root, child); err != nil {
		t.Fatal(err)
	}
	if _, ok := network.Branch("child"); ok {
		t.Fatal("detached child is still visible in the network")
	}
	if err := network.AddInputBranch(child); err != nil {
		t.Fatalf("detached subgraph could not be reattached as an input branch: %v", err)
	}
	if err := network.Validate(); err != nil {
		t.Fatal(err)
	}
	if found, ok := network.Branch("grandchild"); !ok || found != grandchild {
		t.Fatal("reattached descendant is not part of the network")
	}
}

func TestOutputTransformAppliesOnlyToTerminalPredictions(t *testing.T) {
	builder := NewBuilder(NewShape(2)).
		AddDenseLayer(3, LinearActivation{}).
		AddBranch("classification", BodyBranchID).
		AddBranchDenseLayer("classification", 3, LinearActivation{}).
		SetBranchOutputTransform("classification", NewSoftmaxOutputTransform())

	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}

	predictions, err := network.Predict(NewVector([]float64{0.2, 0.4}))
	if err != nil {
		t.Fatal(err)
	}
	if len(predictions) != 1 {
		t.Fatalf("Predict returned %d outputs, want 1", len(predictions))
	}
	probabilities, err := predictions["classification"].Vector()
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, probability := range probabilities {
		sum += probability
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Fatalf("Softmax output does not sum to 1: %v", sum)
	}

	// OutputTransform is a prediction-only operation. Learning uses raw logits.
	rawOutputs, err := network.forward(NewVector([]float64{0.2, 0.4}), false)
	if err != nil {
		t.Fatal(err)
	}
	raw := rawOutputs[network.OutputBranches()[0]]
	expectedLoss, err := (SoftmaxCrossEntropyLoss{}).Forward(raw, NewVector([]float64{0, 1, 0}))
	if err != nil {
		t.Fatal(err)
	}

	optimizer, err := NewSGDOptimizer(0.01)
	if err != nil {
		t.Fatal(err)
	}
	result, err := network.Learn(
		NewVector([]float64{0.2, 0.4}),
		optimizer,
		NewLearningObjective("classification", NewVector([]float64{0, 1, 0}), SoftmaxCrossEntropyLoss{}),
	)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(result.Losses["classification"]-expectedLoss) > 1e-9 {
		t.Fatalf("learning loss used the transformed prediction: got %v, want raw-logit loss %v",
			result.Losses["classification"], expectedLoss)
	}
}

func TestLearningObjectiveCanTargetOnlyOutputBranches(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	intermediate := NewBranch("intermediate")
	intermediate.Layers = append(intermediate.Layers, mustDense(t, 2, 3))
	output := NewBranch("output")
	output.Layers = append(output.Layers, mustDense(t, 3, 1))
	if err := network.AddInputBranch(intermediate); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(intermediate, output); err != nil {
		t.Fatal(err)
	}
	if err := network.Reset(); err != nil {
		t.Fatal(err)
	}

	optimizer, err := NewSGDOptimizer(0.01)
	if err != nil {
		t.Fatal(err)
	}
	_, err = network.Learn(
		NewVector([]float64{0.1, 0.2}),
		optimizer,
		NewLearningObjective("intermediate", NewVector([]float64{0, 0, 0}), MSELoss{}),
	)
	if !errors.Is(err, ErrInvalidBranch) {
		t.Fatalf("expected ErrInvalidBranch when targeting an intermediate branch, got %v", err)
	}
}

func TestLearnCombinesWeightedObjectivesThroughSharedPredecessor(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	trunk := NewBranch("trunk")
	policy := NewBranch("policy")
	value := NewBranch("value")
	trunk.Layers = append(trunk.Layers, mustDense(t, 2, 3))
	policy.Layers = append(policy.Layers, mustDense(t, 3, 2))
	value.Layers = append(value.Layers, mustDense(t, 3, 1))

	if err := network.AddInputBranch(trunk); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(trunk, policy); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(trunk, value); err != nil {
		t.Fatal(err)
	}
	if err := network.Reset(); err != nil {
		t.Fatal(err)
	}

	optimizer, err := NewSGDOptimizer(0.01)
	if err != nil {
		t.Fatal(err)
	}
	result, err := network.Learn(
		NewVector([]float64{0.25, -0.5}),
		optimizer,
		NewLearningObjective("policy", NewVector([]float64{1, 0}), MSELoss{}).WithLossWeight(0.5),
		NewLearningObjective("value", NewVector([]float64{0.25}), MSELoss{}).WithLossWeight(2),
	)
	if err != nil {
		t.Fatalf("learning failed: %v", err)
	}
	if len(result.Losses) != 2 {
		t.Fatalf("expected two objective losses, got %d", len(result.Losses))
	}
	expectedTotal := 0.5*result.Losses["policy"] + 2*result.Losses["value"]
	if math.Abs(result.TotalLoss-expectedTotal) > 1e-12 {
		t.Fatalf("unexpected weighted total loss: got %v, want %v", result.TotalLoss, expectedTotal)
	}
}

func TestZeroWeightObjectiveDoesNotUpdateNetwork(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	output := NewBranch("output")
	layer := mustDense(t, 2, 1)
	output.Layers = append(output.Layers, layer)
	if err := network.AddInputBranch(output); err != nil {
		t.Fatal(err)
	}
	if err := network.Reset(); err != nil {
		t.Fatal(err)
	}
	before := layer.Parameters()

	optimizer, err := NewSGDOptimizer(0.01)
	if err != nil {
		t.Fatal(err)
	}
	_, err = network.Learn(
		NewVector([]float64{0.1, 0.2}),
		optimizer,
		NewLearningObjective("output", NewVector([]float64{1}), MSELoss{}).WithLossWeight(0),
	)
	if err != nil {
		t.Fatal(err)
	}
	after := layer.Parameters()
	if !equalLayerParameters(before, after) {
		t.Fatal("zero-weight objective changed trainable parameters")
	}
}

func equalLayerParameters(a, b *LayerParametersDTO) bool {
	if a == nil || b == nil || len(a.Weights) != len(b.Weights) || len(a.Biases) != len(b.Biases) {
		return false
	}
	for i := range a.Weights {
		if a.Weights[i] != b.Weights[i] {
			return false
		}
	}
	for i := range a.Biases {
		if a.Biases[i] != b.Biases[i] {
			return false
		}
	}
	return true
}

func TestNetworkModelDTORoundTripPreservesTopologyAndOutputTransform(t *testing.T) {
	builder := NewBuilder(NewShape(3)).
		AddInputBranch("input-a").
		AddBranch("policy", "input-a").
		AddBranchDenseLayer("policy", 2, LinearActivation{}).
		SetBranchOutputTransform("policy", NewSoftmaxOutputTransform()).
		AddInputBranch("input-b")

	network, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	network.SetIdentity(&IdentityDTO{
		ID:         "policy-model",
		Name:       "Policy model",
		Version:    "1.0.0",
		Generation: 2,
		CreatedAt:  time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC),
	})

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
	if len(restored.InputBranches()) != 2 || len(restored.Branches()) != 3 {
		t.Fatalf("restored topology has %d input branches and %d branches",
			len(restored.InputBranches()), len(restored.Branches()))
	}
	policy, ok := restored.Branch("policy")
	if !ok {
		t.Fatal("restored policy branch is missing")
	}
	if policy.OutputTransform == nil || policy.OutputTransform.TypeID() != SoftmaxOutputTransformTypeID {
		t.Fatal("output transform was not restored")
	}
	if !restored.ModelLocked() {
		t.Fatal("restored model with identity should be locked")
	}
}

func TestNetworkRejectsTransformOnIntermediateBranch(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	root, child := NewBranch("root"), NewBranch("child")
	root.OutputTransform = NewSoftmaxOutputTransform()
	if err := network.AddInputBranch(root); err != nil {
		t.Fatal(err)
	}
	if err := network.AddSuccessorBranch(root, child); err == nil {
		t.Fatal("expected a branch with an output transform to be rejected when it gains a successor")
	}
	if len(root.Successors()) != 0 {
		t.Fatal("failed successor registration modified the topology")
	}
}

func TestLockedNetworkAllowsPredictionButRejectsLearningAndReset(t *testing.T) {
	builder := NewBuilder(NewShape(2)).
		AddDenseLayer(2, LinearActivation{})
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
		NewLearningObjective(BodyBranchID, NewVector([]float64{0, 1}), MSELoss{}),
	)
	if !errors.Is(err, ErrModelLocked) {
		t.Fatalf("expected ErrModelLocked from Learn, got %v", err)
	}
}

func TestModelIdentityIsCopiedAndGenerationChangesUnlock(t *testing.T) {
	network, err := NewNetwork(NewShape(2))
	if err != nil {
		t.Fatal(err)
	}
	root := NewBranch("root")
	if err := network.AddInputBranch(root); err != nil {
		t.Fatal(err)
	}

	identity := &IdentityDTO{ID: "model-001", Name: "Letters", Version: "1.0.0", Generation: 3}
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
	if err := network.IncrementGeneration(); err != nil {
		t.Fatal(err)
	}
	if network.ModelLocked() {
		t.Fatal("IncrementGeneration should unlock the network")
	}
	if got := network.Identity().Generation; got != 4 {
		t.Fatalf("unexpected generation: got %d, want 4", got)
	}
}
