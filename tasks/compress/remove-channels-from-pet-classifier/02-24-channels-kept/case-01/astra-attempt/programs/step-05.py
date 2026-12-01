# WHY: Analyze alternative weight-derived inner products and pooling contractions, without evaluating any network.
import numpy as np
from scipy.special import ndtr
import sys
sys.path.insert(0,"/work")
from tensor_factor import coeff
W=np.load("/work/source_weights.npz")
D=np.load("/work/tensor_geometry.npz")
A=D["A"].reshape(128,128,7)
gam=D["gamma"]; beta=D["beta"]; F=D["F"]; G=D["G"]
a5=W["conv5_w"].reshape(128,-1).astype(float)
u5=a5/np.linalg.norm(a5,axis=1)[:,None]
c5=u5@u5.T
g5=W["bn5_gamma"].astype(float)
t5=W["bn5_beta"]/g5
q5=coeff(t5,12)
C5=sum(np.outer(g5*q5[:,n-1],g5*q5[:,n-1])*c5**n for n in range(1,13))
var5=(g5*g5+W["bn5_beta"]**2)*ndtr(t5)+g5*W["bn5_beta"]*np.exp(-t5*t5/2)/np.sqrt(2*np.pi)-(g5*(np.exp(-t5*t5/2)/np.sqrt(2*np.pi)+t5*ndtr(t5)))**2
C5+=np.diag(np.maximum(var5-np.diag(C5),0))
C5diag=np.diag(var5)
print("layer5 weight metric eigenvalue fractions",np.cumsum(np.linalg.eigvalsh(C5)[::-1])[[7,15,23,47,95]]/np.trace(C5))
base=A.reshape(128,-1)
def gram_with(C):
    return np.einsum('ick,cd,jdk->ij',A,C,A,optimize=True)
metrics={"raw":np.eye(128),"bn5_diagonal":C5diag,"bn5_weight_tensor":C5}
H=(F*gam).T@(F*gam)
for name,C in metrics.items():
    K=gram_with(C)
    norms=np.sqrt(np.diag(K))
    cg=K/np.outer(norms,norms)
    off=cg[np.triu_indices(128,1)]
    print(name,"norm / BN6 gamma",np.quantile(norms/gam,[0,.1,.5,.9,1]))
    print("pair correlation",np.quantile(off,[0,.1,.5,.9,1]))
    qs=coeff(beta/gam,8)
    print("tensor energies",[round(np.sum(H*np.outer(qs[:,n-1],qs[:,n-1])*cg**n),3) for n in range(1,5)])
    for lag in [1,2,3,4,5,6]:
        cross=np.einsum('ick,cd,idk->i',A[:,:,lag:],C,A[:,:,:7-lag],optimize=True)/(norms**2)
        print("lag",lag,"self-filter cosine average",round(cross.mean(),4))
np.savez("/work/layer5_metric.npz",C5=C5,var5=var5)
