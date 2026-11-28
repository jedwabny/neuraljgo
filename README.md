# neuraljgo

NeuralJGo is a toy/sandbox Go module implementing a minimal neural network from scratch. It is primarily intended for experimentation, learning, and exploring neural network concepts.

A network is structured as a tree of public branches. The root branch is available through `Network.Body`. Child branches are registered directly through their parent using `Branch.AddChild`; each child also retains its `Parent` pointer. Output heads are optional; each output head refers to exactly one branch, and a branch can exist without an output head.

# Install

```sh
go get github.com/jedwabny/neuraljgo
```

# Example (EMNIST)

## Initialize a network

```go
signature := "emnist-letters"
inputShape := neuraljgo.NewShape(28, 28)
outputClasses := 26

nn, err := neuraljgo.NewBuilder(signature, inputShape).
    AddFlattenLayer().
    AddDenseLayer(512, neuraljgo.ReLUActivation{}).
    AddDenseLayer(256, neuraljgo.ReLUActivation{}).
    AddBranch("classification", neuraljgo.BodyBranchID).
    AddBranchDenseLayer("classification", outputClasses, neuraljgo.LinearActivation{}).
    AddOutputHead(
        neuraljgo.ClassificationOutputHeadID,
        "classification",
        neuraljgo.WithSoftmaxTransformation(),
        neuraljgo.WithLoss(neuraljgo.SoftmaxCrossEntropyLoss{}),
        neuraljgo.WithLossWeight(1),
    ).
    Build()
if err != nil {
    return err
}
```

## Learn

Loss functions and their weights are configured on output heads. Each learning objective only supplies an output-head identifier and its target.

```go
result, err := nn.Learn(
    input,
    optimizer,
    neuraljgo.NewLearningObjective(
        neuraljgo.ClassificationOutputHeadID,
        target,
    ),
)
```

## Construct branches directly

The builder is a convenience for common architectures. A network can also be constructed and extended directly:

```go
nn, err := neuraljgo.NewNetwork("feature-model", neuraljgo.NewShape(128))
if err != nil {
    return err
}

bodyLayer, err := neuraljgo.NewDenseLayer(128, 64, neuraljgo.ReLUActivation{})
if err != nil {
    return err
}
nn.Body.Layers = append(nn.Body.Layers, bodyLayer)

features := neuraljgo.NewBranch("features")
if err := nn.Body.AddChild(features); err != nil {
    return err
}
featureLayer, err := neuraljgo.NewDenseLayer(64, 32, neuraljgo.ReLUActivation{})
if err != nil {
    return err
}
features.Layers = append(features.Layers, featureLayer)

// Branches do not require output heads.
auxiliary := neuraljgo.NewBranch("auxiliary")
if err := nn.Body.AddChild(auxiliary); err != nil {
    return err
}

if err := nn.AddOutputHead(
    neuraljgo.PolicyOutputHeadID,
    features,
    neuraljgo.WithLoss(neuraljgo.MSELoss{}),
    neuraljgo.WithLossWeight(0.5),
); err != nil {
    return err
}

if err := nn.Validate(); err != nil {
    return err
}
```

`Network.Validate` checks branch membership, parent relationships, unique IDs, layer shape compatibility, and the one-output-head-per-branch constraint.
