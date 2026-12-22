## [0.3.0] - 2026-12-22

### 🚀 Features

- Add model identity management
- Protect loaded models from accidental modification by locking
- Introduce branch abstraction
- Layer reset clears training cache
- Add branch registration API
- Support adding layers to detached branches without builder
- Initialize dense layer parameters during construction
- Use branch-based architecture in the learning pass
- Complete branch-based Builder implementation

### 🐛 Bug Fixes

- Rename CrossEntropyLoss to CategoricalCrossEntropyLoss
- Improve encapsulation of network components

### 🚜 Refactor

- Separate output transformations from layers
- Adjust the model DTO to branch based architecture
- Use branch based architecture by forward pass
- Replace head objectives with branch objectives
- Cleanup and project restructurization
## [0.2.0] - 2026-11-21

### 🚀 Features

- Introduce tensor Shape type (#2)
- Replace layer size with shape-based contracts (#3)
- Add flatten layer
- SGD Optimizer is exposing learning rate setter
- Accept rank 2 tensor on network input with flatten layer
- Add sigmoid activation function
- Export layers of network and heads

### 🚜 Refactor

- Cleanup files naming
- Improve builder and network separation of concerns

### ⚙️ Miscellaneous Tasks

- Add pre-commit configuration
- Add git-cliff changelog configuration
## [0.1.0] - 2026-10-03
