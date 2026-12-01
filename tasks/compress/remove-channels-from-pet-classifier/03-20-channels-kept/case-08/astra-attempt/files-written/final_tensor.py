
import numpy as np
from consensus_tensor import ConsensusTensor
class FinalTensor(ConsensusTensor):
    def __init__(self):
        super().__init__(degree=12)
        self.metric=np.load("/work/sensitive_metric.npz")["M"]
        self.H=self.Ab.T@self.metric@self.Ab
        self.total=np.sum(self.H*self.Ktt)
