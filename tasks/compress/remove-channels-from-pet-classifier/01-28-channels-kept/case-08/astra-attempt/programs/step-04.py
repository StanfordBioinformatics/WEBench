# WHY: Compare analytic weight-derived moment equations with stored BN parameters;
# no input examples, network evaluations, or activation fitting are used.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import lsq_linear
D=np.load("/work/folded.npz")
F=D["F"].reshape(128,128,7)
b=D["b"]
gamma=np.asarray(W["bn6_gamma"],float)
beta=np.asarray(W["bn6_beta"],float)
g5=np.asarray(W["bn5_gamma"],float)
t5=np.asarray(W["bn5_beta"],float)/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
m5=g5*(phi+t5*ndtr(t5))
v5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*phi)-m5*m5
offset=np.arange(7)-3
valid=np.array([[max(0,min(7,7-d,7-e)-max(0,-d,-e)+1)/8
                 for e in offset] for d in offset])
M=np.einsum("ois,s->oi",F,np.diag(valid))
target=beta-b
print("Gaussian BN5-derived mean range",np.quantile(m5,[0,.25,.5,.75,1]))
print("BN6 mean equation relative residual",np.linalg.norm(M@m5-target)/np.linalg.norm(target))
print("BN6 standardized offsets",np.quantile(beta/gamma,[0,.25,.5,.75,1]))
print("folded filter norm/gamma",np.quantile(np.linalg.norm(F.reshape(128,-1),axis=1)/gamma,[0,.25,.5,.75,1]))
C5=np.load("/work/conv5_weight_correlation.npy")
C5=np.clip(C5,-1,1)
C5relu=(np.sqrt(np.maximum(0,1-C5*C5))+(np.pi-np.arccos(C5))*C5-1)/(np.pi-1)
covs=[np.diag(v5),C5relu*np.sqrt(np.outer(v5,v5)),C5*np.sqrt(np.outer(v5,v5))]
grams=[]
names=[]
for i,C in enumerate(covs):
    for rho in [0.,.25,.5,.75,.95]:
        S=valid*rho**np.abs(offset[:,None]-offset[None,:])
        G=np.einsum("ois,ij,pjt,st->op",F,C,F,S,optimize=True)
        grams.append(G)
        names.append((i,rho))
        ratio=np.diag(G)/(gamma*gamma)
        scale=np.dot(np.diag(G),gamma*gamma)/np.dot(np.diag(G),np.diag(G))
        err=np.linalg.norm(scale*np.diag(G)-gamma*gamma)/np.linalg.norm(gamma*gamma)
        print("metric",i,rho,"variance ratio median",np.median(ratio),"scaled BN variance residual",err)
# Save only weight-derived geometry for subsequent tensor decompositions.
np.savez("/work/geometry.npz",grams=np.stack(grams),gamma=gamma,beta=beta,m5=m5,v5=v5,valid=valid)
