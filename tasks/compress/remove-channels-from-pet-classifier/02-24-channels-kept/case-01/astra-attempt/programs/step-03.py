# WHY: Quantify fixed weight-tensor moments and spatial structure before choosing a tensor-factorisation objective.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
W=np.load("/work/source_weights.npz")
gam=W["bn6_gamma"].astype(float); beta=W["bn6_beta"].astype(float)
s=gam/np.sqrt(W["bn6_var"]+1e-5)
A=(W["conv6_w"]*s[:,None,None,None]).reshape(128,-1)
b=(W["conv6_b"]-W["bn6_mean"])*s+beta
F=W["fc1_w"].astype(float); G=W["fc2_w"].astype(float)
unit=A/np.linalg.norm(A,axis=1)[:,None]
gram=unit@unit.T
t=beta/gam
q=np.stack([ndtr(t)]+[np.exp(-t*t/2)/np.sqrt(2*np.pi)*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n)) for n in range(2,13)],axis=1)
C=F*gam[None,:]
H=C.T@C
print("tensor squared norms by degree:")
for n in range(1,13):
    print(n,np.sum(H*np.outer(q[:,n-1],q[:,n-1])*gram**n))
print("stored-mean tensor constant norm",np.linalg.norm(F@(gam*np.exp(-t*t/2)/np.sqrt(2*np.pi)+beta*ndtr(t))+W["fc1_b"]))
a=A.reshape(128,128,7)
constant=a.mean(axis=2,keepdims=True)
print("conv6 vertical constant energy",np.sum(constant**2)*7/np.sum(a*a))
_,svert,_=np.linalg.svd(a.reshape(-1,7),full_matrices=False)
print("conv6 vertical spectra",svert, "energy",np.cumsum(svert*svert)/sum(svert*svert))
print("gamma / folded kernel norm",np.quantile(gam/np.linalg.norm(A,axis=1),[0,.1,.5,.9,1]))
print("fc2 column norms",np.quantile(np.linalg.norm(G,axis=0),[0,.1,.5,.9,1]))
for n in [1,2,3,4]:
    K=gram**n*np.outer(q[:,n-1],q[:,n-1])
    eig=np.linalg.eigvalsh(C@K@C.T)[::-1].clip(0)
    print("moment output spectrum",n,np.round(eig[:12],4),"fraction 8,16,24",[(r,eig[:r].sum()/eig.sum()) for r in [8,16,24]])
# An isometric coordinate system for the 128 normalized filter directions.
ev,V=np.linalg.eigh(gram)
U=V*np.sqrt(np.maximum(ev,1e-12))[None,:]
np.savez("/work/tensor_geometry.npz",A=A,b=b,F=F,G=G,gamma=gam,beta=beta,U=U,q=q,gram=gram)
