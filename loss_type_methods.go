package neuraljgo

func (MSELoss) TypeID() LossTypeID {
	return MSELossTypeID
}

func (CrossEntropyLoss) TypeID() LossTypeID {
	return CrossEntropyLossTypeID
}

func (SoftmaxCrossEntropyLoss) TypeID() LossTypeID {
	return SoftmaxCrossEntropyLossTypeID
}
