package neuraljgo

import "time"

// ModelFormatVersion identifies the current unfinished model representation.
const ModelFormatVersion = 1

type ModelDTO struct {
	FormatVersion int               `json:"format_version"`
	Identity      *IdentityDTO      `json:"identity,omitempty"`
	Specification *SpecificationDTO `json:"specification"`
	Parameters    *ParametersDTO    `json:"parameters"`
}

// IdentityDTO contains optional metadata identifying and describing a model.
type IdentityDTO struct {
	ID             string    `json:"id"`
	Name           string    `json:"name"`
	Description    string    `json:"description"`
	Version        string    `json:"version"`
	Generation     int       `json:"generation"`
	Task           string    `json:"task"`
	DatasetName    string    `json:"dataset_name"`
	DatasetVersion string    `json:"dataset_version"`
	CreatedAt      time.Time `json:"created_at"`
}

type SpecificationDTO struct {
	InputShape Shape                    `json:"input_shape"`
	Branches   []*BranchSpecificationDTO `json:"branches"`
}

type ParametersDTO struct {
	Branches map[BranchID][]*LayerParametersDTO `json:"branches"`
}

// BranchSpecificationDTO describes one branch and the branches that provide
// its inputs. Multiple predecessors can be serialized for future DAG support,
// but the current execution engine requires exactly one predecessor for
// non-input branches.
type BranchSpecificationDTO struct {
	ID              BranchID                 `json:"id"`
	PredecessorIDs  []BranchID               `json:"predecessor_ids,omitempty"`
	OutputTransform OutputTransformTypeID    `json:"output_transform,omitempty"`
	Layers          []*LayerSpecificationDTO `json:"layers"`
}

type LayerSpecificationDTO struct {
	TypeID LayerTypeID `json:"type_id"`

	InputShape  Shape `json:"input_shape"`
	OutputShape Shape `json:"output_shape"`

	Activation  *ActivationModelDTO  `json:"activation,omitempty"`
	Initializer *InitializerModelDTO `json:"initializer,omitempty"`
}

type LayerParametersDTO struct {
	Weights []float64 `json:"weights,omitempty"`
	Biases  []float64 `json:"biases,omitempty"`
}

type ActivationModelDTO struct {
	TypeID ActivationTypeID `json:"type_id"`
}

type InitializerModelDTO struct {
	TypeID InitializerTypeID `json:"type_id"`
}
