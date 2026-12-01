# WHY: Inspect the selected weight factors and compute BN-based analytic offset corrections; no network is run.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr
S=np.load('/work/source_weights.npz')
G=np.load('/work/pooled_geometry.npz')
Z=np.load('/work/pooled_best.npz')
D,E,L,H=[Z[k] for k in ['D','E','L','H']]
N=G['N'];gam=G['gam'];beta=G['beta'];Ci=G['Ci'];Vh=G['Vh'];q=G['q']
Bnl=D@Ci@Vh
Bl=L@Ci@Vh
center_nl=D@Ci@q
center_l=L@Ci@q
print("linear channel count",len(L))
print("rectified filter norms",np.round(np.linalg.norm(Bnl,axis=1),4))
print("linear filter norms",np.round(np.linalg.norm(Bl,axis=1),4))
print("rectified fc1 column norms",np.round(np.linalg.norm(E,axis=0),4))
print("linear first-moment column norms",np.round(np.linalg.norm(H,axis=0),4))
print("rectified centering biases",np.round(center_nl,4))
print("linear centering biases",np.round(center_l,4))
# Positionwise scale and offset summaries from the constructed weight metric.
Rpq=G['Rpq'];pad=G['pad_basis']
posgram=Rpq[np.arange(8),np.arange(8)]
def stats(X,threshold):
    shift=X@pad
    total=np.einsum('id,pde,ie->ip',X,posgram,X)
    within=np.maximum(total-shift**2,1e-12)
    sd=np.sqrt(within)
    mu=threshold[:,None]+shift
    t=mu/sd
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    mean=(sd*phi+mu*ndtr(t)).mean(1)
    slope=ndtr(t).mean(1)
    return mean,slope,sd,shift
told=beta/gam
tnew=float(np.average(told,weights=np.linalg.norm(S['fc1_w'],axis=0)**2))
ms,ps,sds,shifts=stats(N,told)
mn,pn,sdn,shiftn=stats(D,np.full(len(D),tnew))
pbar=float(ndtr(tnew))
bias_correction=(S['fc1_w']*gam)@ms-E@mn
print("common rectified normalized bias",tnew,"linear gain",pbar)
print("source rectifier-mean summary",np.percentile(ms,[0,25,50,75,100]))
print("candidate rectifier-mean summary",np.round(mn,4))
print("candidate average analytic slopes",np.round(pn,4))
print("source average analytic slope percentiles",np.percentile(ps,[0,25,50,75,100]))
print("fc1 analytic mean correction norm/max",np.linalg.norm(bias_correction),np.max(np.abs(bias_correction)))
print("source fc1 analytic mean norm",np.linalg.norm(S['fc1_b']+(S['fc1_w']*gam)@ms))
np.savez('/work/selected_mapping.npz',Bnl=Bnl,Bl=Bl,E=E,H=H,center_nl=center_nl,
         center_l=center_l,tnew=tnew,pbar=pbar,ms=ms,mn=mn,bias_correction=bias_correction)
