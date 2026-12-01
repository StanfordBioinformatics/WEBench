# WHY: Derive horizontal pooling weights from shifted conv5 coefficient products.
# This uses only parameter autocorrelations, not images or observed activations.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
from tensor_compress import S,F,FT,CT
import numpy as np
G=np.load("/work/geometry.npz")
p=S["conv5_w"].astype(float)[:,:,0,:]
pn=np.sqrt(np.sum(p*p,axis=(1,2)))
# Task-sensitive channel metric, derived from the linear conv6--fc1 weight product.
v=S["conv6_w"].astype(float)[:,:,:,0]
v/=np.sqrt(S["bn6_var"]+1e-5)[:,None,None]
fv=np.einsum("oi,ick->ock",FT*CT[1][None,:],v,optimize=True)
importance=np.einsum("ock,odk->cd",fv,fv,optimize=True)
var5=G["var5"]
vals=[]
for lag in range(8):
    if lag<7:
        c=np.einsum("ica,jca->ij",p[:,:,:7-lag],p[:,:,lag:],optimize=True)
        c/=pn[:,None]*pn[None,:]
        cov=(.65*c+.35*c*c)*np.sqrt(var5[:,None]*var5[None,:])
        val=np.sum(importance*cov)
    else:val=0.
    vals.append(val)
rh=np.array(vals)/vals[0]
# The isotropic component of the chosen channel metric has zero nonzero-lag correlation.
rh[1:]*=.8
rho=np.array([[rh[abs(i-j)] for j in range(8)] for i in range(8)])
print("Horizontal coefficient correlations",rh)
print("Horizontal geometry eigenvalues",np.linalg.eigvalsh(rho))
factors=np.array([np.mean(rho**n) for n in range(1,9)])
factors/=factors[0]
print("Relative tensor-order weights after horizontal pooling",factors)
np.save("/work/horizontal_degree_weights.npy",factors)
