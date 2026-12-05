# neuraljgo

NeuralJGo is a toy/sandbox Go module implementing a minimal neural network from scratch. It is primarily intended for experimentation, learning, and exploring neural network concepts.

A network is assembled from sequential processing branches. The network input can feed multiple input branches, and each branch can have multiple successor branches. A branch currently accepts at most one predecessor; multiple predecessors and branch-merging operations are reserved for future DAG support.

The network output branches are derived from the topology: **a branch with no successors is an output branch**. `Predict` returns predictions only for these terminal branches; intermediate branch outputs are kept internal.

# Install

```sh
go get github.com/jedwabny/neuraljgo
```

# Construct a network

```go
network, err := neuraljgo.NewNetwork(neuraljgo.NewShape(128))
if err != nil {
    return err
}

features := neuraljgo.NewBranch("features")
policy := neuraljgo.NewBranch("policy")
value := neuraljgo.NewBranch("value")

if err := network.AddInputBranch(features); err != nil {
    return err
}

featureLayer, err := neuraljgo.NewDenseLayer(128, 64, neuraljgo.ReLUActivation{})
if err != nil {
    return err
}
features.Layers = append(features.Layers, featureLayer)

policyLayer, err := neuraljgo.NewDenseLayer(64, 8, neuraljgo.LinearActivation{})
if err != nil {
    return err
}
policy.Layers = append(policy.Layers, policyLayer)

valueLayer, err := neuraljgo.NewDenseLayer(64, 1, neuraljgo.LinearActivation{})
if err != nil {
    return err
}
value.Layers = append(value.Layers, valueLayer)

if err := network.AddSuccessorBranch(features, policy); err != nil {
    return err
}
if err := network.AddSuccessorBranch(features, value); err != nil {
    return err
}

// Softmax is applied to policy predictions, not to the training computation.
policy.OutputTransform = neuraljgo.NewSoftmaxOutputTransform()

if err := network.Validate(); err != nil {
    return err
}
if err := network.Reset(); err != nil {
    return err
}
```

The example has one input branch and two terminal output branches:

```text
                 Network input
                       |
                    features
                    /      \
                policy    value
                output    output
```

Multiple input branches can be registered independently with `AddInputBranch`. Each receives the same network input tensor.

# Predict

```go
predictions, err := network.Predict(input)
if err != nil {
    return err
}

policyPrediction := predictions["policy"]
valuePrediction := predictions["value"]
```

An output branch is determined by topology, not by a separate output registration: **a branch with no successors is an output branch**. Adding a successor automatically makes its predecessor an intermediate branch. Intermediate branch outputs are not returned by `Predict`.

# Output transforms

An `OutputTransform` is a lightweight operation applied to a terminal branch's output when `Predict` produces the public prediction. It is not a layer, is not executed during `Learn`, and does not participate in backpropagation.

For example, `SoftmaxOutputTransform` converts raw logits into probabilities for prediction. During learning, use `SoftmaxCrossEntropyLoss` directly with the raw logits:

```go
result, err := network.Learn(
    input,
    optimizer,
    neuraljgo.NewLearningObjective(
        "policy",
        policyTarget,
        neuraljgo.SoftmaxCrossEntropyLoss{},
    ),
)
```

A regular `SoftmaxLayer` added to a branch is different: it is part of the branch's sequential computation and participates in backpropagation. Since `OutputTransform` is prediction-only, a loss function used by `Learn` always receives the raw branch output, not the transformed prediction.

# Learning objectives

A `LearningObjective` selects an output branch and supplies its target, loss function, and optional loss weight. Intermediate branches do not have their own user-configurable objectives. They receive gradients from their successors automatically.

```go
policyObjective := neuraljgo.NewLearningObjective(
    "policy",
    policyTarget,
    neuraljgo.SoftmaxCrossEntropyLoss{},
).WithLossWeight(1)

valueObjective := neuraljgo.NewLearningObjective(
    "value",
    valueTarget,
    neuraljgo.MSELoss{},
).WithLossWeight(0.5)

result, err := network.Learn(input, optimizer, policyObjective, valueObjective)
if err != nil {
    return err
}
```

The losses and their weights belong to the learning objectives, not to branches or output transforms. The total loss is the sum of each objective's loss multiplied by its weight. A zero-weight objective is evaluated and reported but contributes no gradient.

# Topology limitations

Branch relationships are exposed as read-only `Predecessors()` and `Successors()` views. Use `Network.AddInputBranch` and `Network.AddSuccessorBranch` to construct the topology.

The relationship names are plural to accommodate a future directed acyclic graph (DAG). Currently, however, every non-input branch must have exactly one predecessor. The execution engine does not yet support multiple-input branches or merge operations. The public topology API and model specification preserve this extension direction without implying that arbitrary DAG execution is already implemented.

# Model identity and locking

A network can carry optional identity metadata. Restoring a model with an identity locks it against `Network.Learn` and `Network.Reset`. Updating its generation or assigning a different identity unlocks it.

```go
network.SetIdentity(&neuraljgo.IdentityDTO{
    ID:         "letters-model",
    Name:       "Letters classifier",
    Version:    "1.0.0",
    Generation: 1,
    Task:       "classification",
})

model := network.ModelDTO()
loaded, err := neuraljgo.BuildFromModel(model)
if err != nil {
    return err
}

// Prediction is still available while the loaded model is locked.
prediction, err := loaded.Predict(input)

// Start another training generation.
if err := loaded.IncrementGeneration(); err != nil {
    return err
}
```

Model persistence contains the branch topology, layers, output transforms, parameters, and optional identity. Learning objectives are supplied at training time and are not part of the model architecture.
