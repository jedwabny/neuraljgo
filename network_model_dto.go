package neuraljgo

const CurrentModelFormatVersion = 2

type ModelDTO struct {
	FormatVersion int               `json:"format_version"`
	Metadata      *MetadataDTO      `json:"metadata"`
	Specification *SpecificationDTO `json:"specification"`
	Parameters    *ParametersDTO    `json:"parameters"`
}

type MetadataDTO struct {
	Signature string `json:"signature"`
}

type SpecificationDTO struct {
	InputShape  Shape                                  `json:"input_shape"`
	Branches    []*BranchSpecificationDTO              `json:"branches,omitempty"`
	OutputHeads map[HeadID]*OutputHeadSpecificationDTO `json:"output_heads,omitempty"`

	// Legacy fields retained for reading format version 1 models.
	BodyLayers []*LayerSpecificationDTO `json:"body_layers,omitempty"`
}

type ParametersDTO struct {
	Branches map[BranchID][]*LayerParametersDTO `json:"branches,omitempty"`

	// Legacy fields retained for reading format version 1 models.
	BodyLayers  []*LayerParametersDTO               `json:"body_layers,omitempty"`
	OutputHeads map[HeadID]*OutputHeadParametersDTO `json:"output_heads,omitempty"`
}

type BranchSpecificationDTO struct {
	ID       BranchID                 `json:"id"`
	ParentID *BranchID                `json:"parent_id,omitempty"`
	Layers   []*LayerSpecificationDTO `json:"layers"`
}

type OutputHeadSpecificationDTO struct {
	BranchID   BranchID             `json:"branch_id"`
	LossTypeID LossTypeID           `json:"loss_type_id,omitempty"`
	Transformation TransformationTypeID `json:"transformation,omitempty"`

	// Legacy fields retained for reading format version 1 models.
	HeadLayers            []*LayerSpecificationDTO `json:"head_layers,omitempty"`
	SoftmaxTransformation bool                      `json:"softmax_transformation,omitempty"`
}

type OutputHeadParametersDTO struct {
	// Legacy field retained for reading format version 1 models.
	HeadLayers []*LayerParametersDTO `json:"head_layers,omitempty"`
}

type HeadSpecificationDTO = OutputHeadSpecificationDTO
type HeadParametersDTO = OutputHeadParametersDTO

type LayerSpecificationDTO struct {
	TypeID LayerTypeID `json:"type_id"`

	InputShape  Shape `json:"input_shape"`
	OutputShape Shape `json:"output_shape"`

	Activation  *ActivationModelDTO  `json:"activation"`
	Initializer *InitializerModelDTO `json:"initializer"`
}

type LayerParametersDTO struct {
	Weights []float64 `json:"weights"`
	Biases  []float64 `json:"biases"`
}

type ActivationModelDTO struct {
	TypeID ActivationTypeID `json:"type_id"`
}

type InitializerModelDTO struct {
	TypeID InitializerTypeID `json:"type_id"`
}
