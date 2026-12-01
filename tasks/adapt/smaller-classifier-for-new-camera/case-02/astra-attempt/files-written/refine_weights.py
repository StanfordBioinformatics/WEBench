
import numpy as np
from sparse_decoder import sparse_decode
def refine_basis(raw,metric,P,importance,steps=12,penalty=2.):
    a=raw.reshape(len(raw),-1)
    gram=a@metric@a.T
    imp=np.maximum(np.asarray(importance),1e-10)
    imp/=np.mean(imp)
    targetnorm=np.sqrt(np.maximum(np.diag(gram),1e-12))
    shape=(P.shape[0],)+raw.shape[1:]
    def state(P):
        b=P@a
        bn=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",b,metric,b),1e-12))
        P=P/bn[:,None]
        b=(P@a).reshape(shape)
        D,err,defect=sparse_decode(raw,b,metric,top=6,penalty=penalty)
        e=np.eye(len(raw))-D@P
        er=np.einsum("ij,jk,ik->i",e,gram,e)
        value=np.sum(imp*(er+penalty*(defect*targetnorm)**2))
        return P,b,D,value,err,defect
    P,b,D,value,err,defect=state(P)
    history=[value]
    for step in range(steps):
        H=D.T@(imp[:,None]*D)
        ridge=.03*np.trace(H)/max(len(H),1)
        proposal=np.linalg.solve(H+ridge*np.eye(len(H)),
                                 D.T*imp[None,:]+ridge*P)
        accepted=None
        for rate in (1.,.5,.25,.125):
            trial=state((1-rate)*P+rate*proposal)
            if trial[3]<value*(1-1e-6):
                accepted=trial
                break
        if accepted is None:
            break
        P,b,D,value,err,defect=accepted
        history.append(value)
    return b,P,D,err,defect,np.array(history)
