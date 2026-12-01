# WHY: Inspect downstream importance using only stored biases and algebraic Gram/tensor quantities.
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
import sys
sys.path.insert(0,'/work')
from ensemble_factorize import load_ensemble
from factorize import coefficients
import numpy as np
from scipy.special import ndtr
fac=load_ensemble()
S=np.load('/work/folded.npz')
# Undo each geometry's normalization of its horizontal first-degree pooling factor.
rhos=[.5,.25,.75,.5,.5]
lags=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
cov=np.zeros((128,128))
for w,f,rho in zip(fac.weights,fac.facets,rhos):
    h1=np.mean(rho**lags)
    mean_delta=f.source_mean-fac.source_mean
    cov+=w*(h1*f.Kss+np.outer(mean_delta,mean_delta))
head_mean=S['d']+fac.G@fac.source_mean
head_cov=fac.G@cov@fac.G.T
sd=np.sqrt(np.maximum(np.diag(head_cov),1e-12))
corr=head_cov/np.outer(sd,sd)
a=head_mean/sd
p=ndtr(a)
_,gatecoef=coefficients(a,40)
P=np.outer(p,p)
for n in range(1,41):
    P+=np.outer(gatecoef[n],gatecoef[n])*corr**n
P+=np.diag(np.maximum(p-np.diag(P),0))
H=S['H']-S['H'].mean(axis=0,keepdims=True)
Qgate=(H.T@H)*P
Qgate*=128/np.trace(Qgate)
Qold=fac.Q
print('weight-derived fc1 mean percentiles',np.percentile(head_mean,[0,25,50,75,100]))
print('weight-derived fc1 standard deviation percentiles',np.percentile(sd,[0,25,50,75,100]))
print('gate-scale percentiles',np.percentile(p,[0,25,50,75,100]))
print('metric Frobenius cosine',np.sum(Qold*Qgate)/np.linalg.norm(Qold)/np.linalg.norm(Qgate))
print('old metric eigenvalues',np.round(np.linalg.eigvalsh(Qold)[-15:][::-1],3))
print('gate metric eigenvalues',np.round(np.linalg.eigvalsh(Qgate)[-15:][::-1],3))
# Blend the gate-aware metric with the original conservative gate-independent metric.
Q=.5*Qold+.5*Qgate
np.savez('/work/head_metric.npz',Q=Q,Qgate=Qgate,Qold=Qold,
         head_mean=head_mean,head_cov=head_cov)
