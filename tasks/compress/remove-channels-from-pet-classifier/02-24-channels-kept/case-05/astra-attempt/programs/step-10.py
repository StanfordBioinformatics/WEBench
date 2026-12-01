# WHY: Measure partial traces of weight-product tensors as a weight-only robustness diagnostic.
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
S=np.load("/work/pooled_setup.npz")
Z=np.load("/work/pooled_tensor_16_factor.npz")
U=S["U"]; Q=Z["q"]; O=S["O"]; A=Z["A"]
W=np.load("/work/source_weights.npz")
H=W["fc2_w"].astype(float); H-=H.mean(axis=0,keepdims=True)
rw=np.sqrt(np.sum(H*H,axis=0)); rw/=np.sqrt(np.mean(rw*rw))
OM=O*rw[:,None]; AM=A*rw[:,None]
ts=S["t"]; t=Z["t"]
phs=np.exp(-ts*ts/2)/np.sqrt(2*np.pi)
ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
Css=U@U.T; Csc=U@Q.T; Ccc=Q@Q.T
for n in range(2,7):
    cs=phs*eval_hermitenorm(n-2,-ts)/np.sqrt(math.factorial(n))
    cc=ph*eval_hermitenorm(n-2,-t)/np.sqrt(math.factorial(n))
    for rank in range(n-2,-1,-2):
        e0=np.sum((OM.T@OM)*np.outer(cs,cs)*Css**rank)
        er=e0+np.sum((AM.T@AM)*np.outer(cc,cc)*Ccc**rank)
        er-=2*np.sum((OM.T@AM)*np.outer(cs,cc)*Csc**rank)
        print("order",n,"contracted rank",rank,"source norm squared",e0,"error squared",er)
