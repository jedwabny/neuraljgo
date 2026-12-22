# neuraljgo

NeuralJGo is a toy/sandbox Go module implementing a minimal neural network from scratch. It is primarily intended for experimentation, learning, and exploring neural network concepts.

Neural network is composed of branches organized as a single rooted tree, forming a restricted directed acyclic graph (DAG).
The root branch receives the network input. Each branch can have multiple successors and at most one predecessor.

Each branch contains a sequence of layers.

Terminal branches constitute the network outputs.

An optional output transformation, such as Softmax, is a lightweight operation applied to terminal branch outputs after the branch layers have processed the input during Predict. It is not a layer, is not executed during Learn, and does not participate in backpropagation.

A network can carry optional identity metadata. Restoring a model with an identity locks it against operations that modify trainable parameters, such as Learn and Reset.
Incrementing the model generation or assigning a different identity unlocks the network allowing further parameter modifications.

# Install

go get github.com/jedwabny/neuraljgo

# examples

## Construct network with builder

This example uses a single root branch named body.

```go
inputShape := neuraljgo.NewShape(28, 28)
outputClasses := 26

network, err := neuraljgo.NewBuilder().
    AddBranch(
            neuraljgo.BodyBranchID,
            neuraljgo.WithBuilderBranchInputShape(inputShape),
            neuraljgo.WithBuilderBranchOutputTransformation(neuraljgo.SoftmaxTransformation{})).
    AddFlattenLayer().
    AddDenseLayer(256, neuraljgo.ReLUActivation{}).
    AddDenseLayer(64, neuraljgo.ReLUActivation{}).
    AddDenseLayer(outputClasses, neuraljgo.LinearActivation{}).
    Build()
```

## Prediction

Predict method performs a forward pass for the given input and returns predictions for all terminal branches.

Configured output transformations are applied to terminal branches.

```go
predictions, err := network.Predict(input)
if err != nil {
    return -1, err
}

prediction, ok := predictions[neuraljgo.BodyBranchID]
if !ok {
    return -1, fmt.Errorf("prediction not found")
}
```

## Learning objectives

Learning objective selects terminal branch and supplies its target, loss function, and loss weight.

Intermediate branches do not have their own user-configurable objectives. They receive gradients propagated from their successors automatically.

The total loss is the sum of each objective loss multiplied by its weight. A zero-weight objective is evaluated and reported but contributes no gradient.

```go
learningObjective := neuraljgo.NewLearningObjective(
    neuraljgo.BodyBranchID, target, neuraljgo.SoftmaxCrossEntropyLoss{}, 1.0)

learningResult, err = network.Learn(imageTensor, optimizer, learningObjective)
if err != nil {
    return err
}
```
