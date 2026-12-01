# WHY: Convert the selected weight factorization into the required tensors, with analytic BN-based gain/offset corrections.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,'/work')
import numpy as np
from scipy.linalg import solve
from scipy.special import ndtr
from pooled_factor import PooledFactorization

S=np.load('/work/source_weights.npz')
G=np.load('/work/pooled_geometry.npz')
Z=np.load('/work/pooled_best.npz')
settings=np.load('/work/pooled_objective_settings.npz')
D,L=Z['D'],Z['L']
N=G['N'];gam=G['gam'];beta=G['beta']
V=S['fc1_w'].astype(float)*gam[None,:]
Qh=np.load('/work/output_metric.npz')['Qh']
tnew=float(np.average(beta/gam,weights=np.linalg.norm(S['fc1_w'],axis=0)**2))
pbar=float(ndtr(tnew))
posgram=G['Rpq'][np.arange(8),np.arange(8)]
pad=G['pad_basis']
def moment_summaries(X,threshold):
    shift=X@pad
    total=np.einsum('id,pde,ie->ip',X,posgram,X)
    sd=np.sqrt(np.maximum(total-shift**2,1e-12))
    mu=threshold[:,None]+shift
    t=mu/sd
    mean=(sd*np.exp(-t*t/2)/np.sqrt(2*np.pi)+mu*ndtr(t)).mean(1)
    gain=ndtr(t).mean(1)
    return mean,gain
ms,ps=moment_summaries(N,beta/gam)
mn,pn=moment_summaries(D,np.full(len(D),tnew))

obj=PooledFactorization(N,V,G['Rpq'],settings['coeff'],m=len(L))
Rbar=obj.Rbar
SR=L@Rbar
invSR=solve(SR@L.T,SR,assume_a='pos')
Rproj=Rbar-SR.T@invSR
# Least squares between gain-adjusted first-order weight products and the
# same higher-order weight tensors. No observed network behavior is involved.
V1=V*(ps/pbar)[None,:]
D1=D*(pn/pbar)[:,None]
cross=np.matmul(obj.NR,D.T)
selfgram=np.matmul(np.matmul(D,obj.R),D.T)
Kcross=obj.kernel(cross).mean(0)
Kself=obj.kernel(selfgram).mean(0)
right=V1@N@Rproj@D1.T+V@Kcross
normal=D1@Rproj@D1.T+Kself+obj.ridge*np.eye(len(D))
E=solve(normal,right.T,assume_a='pos').T
Hmodel=(V1@N-E@D1)@invSR.T
Hactual=pbar*Hmodel

# Rotate only the linear subspace to reduce the magnitude of constant cancellation.
_,_,vh=np.linalg.svd(Hactual,full_matrices=False)
vmin=vh[-1]
target=np.ones(len(L))/np.sqrt(len(L))
u=vmin-target
O=np.eye(len(L)) if np.linalg.norm(u)<1e-12 else np.eye(len(L))-2*np.outer(u,u)/(u@u)
L=O@L
Hactual=Hactual@O.T
linear_shift=128.0

physical=np.vstack((D,L))@G['Ci']@G['Vh']
centering=np.vstack((D,L))@G['Ci']@G['q']
conv_bias=centering+np.r_[np.full(len(D),tnew),np.full(len(L),linear_shift)]
fcweight=np.hstack((E,Hactual))
fcbias=S['fc1_b'].astype(float)+V@ms-E@mn-Hactual@np.full(len(L),linear_shift)
arrays=dict(conv6_w=physical.reshape(16,128,7,1),
            conv6_b=conv_bias,fc1_w=fcweight,fc1_b=fcbias)
arrays={k:np.asarray(v,dtype=np.float64) for k,v in arrays.items()}
assert set(arrays)=={'conv6_w','conv6_b','fc1_w','fc1_b'}
for k,v in arrays.items():
    assert np.isfinite(v).all() and np.abs(v).max()<=1e6
    print(k,v.shape,v.dtype,"maximum absolute value",float(np.abs(v).max()))
np.savez('/work/answer.npz',**arrays)

# Report weight-product residuals only.
Eold=Z['E']
H_old=(V1@N-Eold@D1)@invSR.T
def weighted_objective(E,H):
    residual=V1@N-E@D1-H@Z['L']
    first=np.sum((Qh@residual@Rbar)*(Qh@residual))
    Ew=Qh@E;Vw=Qh@V
    higher=np.sum((Vw.T@Vw)*obj.K0)-2*np.sum((Vw.T@Ew)*Kcross)+np.sum((Ew.T@Ew)*Kself)
    regularizer=obj.ridge*np.linalg.norm(Ew)**2
    return first,higher,regularizer
oldparts=weighted_objective(Eold,H_old)
newparts=weighted_objective(E,Hmodel)
print("gain-adjusted weight-objective terms before",oldparts)
print("gain-adjusted weight-objective terms after",newparts)
print("selected split",len(D),"rectified +",len(L),"positive-biased linear channels")
print("file written /work/answer.npz")
np.savez('/work/final_design_record.npz',linear_shift=linear_shift,threshold=tnew,
         source_gain=ps,candidate_gain=pn,source_mean_summary=ms,candidate_mean_summary=mn,
         objective_before=oldparts,objective_after=newparts)
