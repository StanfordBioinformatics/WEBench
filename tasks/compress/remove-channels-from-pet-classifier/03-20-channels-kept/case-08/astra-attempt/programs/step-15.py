# WHY: Derive a classifier sensitivity Gram from weight-tensor coefficients, without evaluating any input.
import sys,numpy as np
from scipy.special import ndtr,eval_hermitenorm,factorial
sys.path.insert(0,"/work")
from consensus_tensor import ConsensusTensor
obj=ConsensusTensor()
D=np.load("/work/folded.npz")
Hcov=obj.Ab@obj.Ktt@obj.Ab.T
std=np.sqrt(np.maximum(np.diag(Hcov),1e-12))
offset=D["c"]+obj.Ab@obj.ms
t=offset/std
p=ndtr(t)
R=Hcov/std[:,None]/std[None,:]
R=np.clip(R,-1,1)
ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
gate=np.outer(p,p)
for n in range(1,25):
    coeff=ph*eval_hermitenorm(n-1,-t)/np.sqrt(factorial(n))
    gate+=np.outer(coeff,coeff)*R**n
np.fill_diagonal(gate,p)
Q=obj.metric.copy()
np.fill_diagonal(Q,np.diag(Q)/2)
sensitive=4*Q*gate
balanced=.5*obj.metric+.5*sensitive
print("classifier scalar coefficient/std quantiles",np.quantile(t,[0,.1,.25,.5,.75,.9,1]))
print("gate coefficient quantiles",np.quantile(p,[0,.1,.25,.5,.75,.9,1]))
print("sensitivity metric eigenvalue quantiles",np.quantile(np.linalg.eigvalsh(sensitive),[0,.5,.9,1]))
print("relative metric change",np.linalg.norm(balanced-obj.metric)/np.linalg.norm(obj.metric))
np.savez("/work/sensitive_metric.npz",M=balanced,gate=gate,p=p)
