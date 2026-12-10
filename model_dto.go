package neuraljgo

import "time"

const ModelFormatVersion = 1

type ModelDTO struct {
	FormatVersion int                    `json:"format_version"`
	Identity      *ModelIdentityDTO      `json:"identity"`
	Specification *ModelSpecificationDTO `json:"specification"`
	Parameters    *ModelParametersDTO    `json:"parameters"`
}

// IdentityDTO contains optional metadata identifying and describing a model.
type ModelIdentityDTO struct {
	ID             string    `json:"id"`              // Stable model identifier, e.g. "model-0001".
	Name           string    `json:"name"`            // Human-readable model name, e.g. "LettersClassifier".
	Description    string    `json:"description"`     // Model description.
	Version        string    `json:"version"`         // Model release version, e.g. "0.0.1".
	Generation     int       `json:"generation"`      // Training generation, e.g. 5.
	Task           string    `json:"task"`            // Intended machine learning task.
	DatasetName    string    `json:"dataset_name"`    // Training dataset name.
	DatasetVersion string    `json:"dataset_version"` // Training dataset revision.
	CreatedAt      time.Time `json:"created_at"`      // Model artifact creation time.
}

type ModelSpecificationDTO struct {
	Branches []*ModelBranchSpecificationDTO `json:"branches"`
}

type ModelParametersDTO struct {
	Branches []*ModelBranchParametersDTO `json:"branches"`
}

type ModelBranchSpecificationDTO struct {
	ID                   BranchID                      `json:"id"`
	PredecessorID        BranchID                      `json:"predecessor_id"`
	Layers               []*ModelLayerSpecificationDTO `json:"layers"`
	OutputTransformation ModelTransformationDTO        `json:"output_transformation"`
}

type ModelBranchParametersDTO struct {
	ID     BranchID                   `json:"id"`
	Layers []*ModelLayerParametersDTO `json:"layers"`
}

type ModelLayerSpecificationDTO struct {
	TypeID LayerTypeID `json:"type_id"`

	InputShape  Shape `json:"input_shape"`
	OutputShape Shape `json:"output_shape"`

	Activation  *ModelActivationDTO  `json:"activation"`
	Initializer *ModelInitializerDTO `json:"initializer"`
}

type ModelLayerParametersDTO struct {
	Weights []float64 `json:"weights"` // Raw Tensor data
	Biases  []float64 `json:"biases"`  // Raw Tensor data
}

type ModelActivationDTO struct {
	TypeID ActivationTypeID `json:"type_id"`
}

type ModelInitializerDTO struct {
	TypeID InitializerTypeID `json:"type_id"`
}

type ModelTransformationDTO struct {
	TypeID TransformationTypeID `json:"type_id"`
}
