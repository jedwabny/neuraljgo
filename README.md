# neuraljgo

NeuralJGo is a toy/sandbox Go module implementing a minimal neural network from scratch. It is primarily intended for experimentation, learning, and exploring neural network concepts.

A network is structured as a tree of public branches. The root branch is available through `Network.Body` and is also included in `Network.Branches`. Every other branch identifies its parent. Output heads are optional and each output head refers to one branch; a branch can exist without an output head.

# Install

```sh
go get github.com/jedwabny/neuraljgo
```

# Example (EMNIST)

## Initialize a network with the builder

```go
signature := "emnist-letters"
inputShape := neuraljgo.NewShape(28, 28)
outputClasses := 26

nn, err := neuraljgo.NewBuilder(signature, inputShape).
    AddFlattenLayer().
    AddDenseLayer(512, neuraljgo.ReLUActivation{}).
    AddDenseLayer(256, neuraljgo.ReLUActivation{}).
    AddHead(neuraljgo.ClassificationHead).
    AddHeadDenseLayer(neuraljgo.ClassificationHead, outputClasses, neuraljgo.LinearActivation{}).
    WithHeadSoftmaxTransformation(neuraljgo.ClassificationHead).
    WithHeadLoss(neuraljgo.ClassificationHead, neuraljgo.SoftmaxCrossEntropyLoss{}).
    Build()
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

features := neuraljgo.NewBranch("features", nn.Body)
featureLayer, err := neuraljgo.NewDenseLayer(64, 32, neuraljgo.ReLUActivation{})
if err != nil {
    return err
}
features.Layers = append(features.Layers, featureLayer)
if err := nn.AddBranch(features); err != nil {
    return err
}

// Branches do not require output heads.
auxiliary := neuraljgo.NewBranch("auxiliary", nn.Body)
if err := nn.AddBranch(auxiliary); err != nil {
    return err
}

if err := nn.AddOutputHead(neuraljgo.PolicyHead, features); err != nil {
    return err
}
if err := nn.Validate(); err != nil {
    return err
}
```

`Network.Validate` checks branch membership, parent relationships, unique IDs, layer shape compatibility, and the one-output-head-per-branch constraint.
