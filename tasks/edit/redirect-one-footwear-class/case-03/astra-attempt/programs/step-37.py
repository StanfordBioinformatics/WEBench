# WHY: Construct four analytic, weight-only subspace decoders; no behavior files, activations, or labels are read.
import numpy as np, itertools, json
from scipy.optimize import nnls
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3']);G=np.c_[B,d['b2']]
other=[0,1,2,3,4,6,8]
paths={'foot':(.5*(C[5]+C[7])-C[other].mean(0))@B,
       'merged':(C[5]-C[other].mean(0))@B}
# Reproduce the previously specified output-weight-only carrier calculation.
pool=np.flatnonzero((B.sum(1)<-1.5)&(np.linalg.norm(C,axis=0)<0.23))
P=np.eye(9)-np.ones((9,9))/9
target=np.zeros(9);target[7]=1;target[5]=-1
best=None
for J in itertools.combinations(pool.tolist(),4):
    coeff,err=nnls(P@C[:9,J],P@target)
    out=C[:9,list(J)]@coeff
    if np.min(coeff)>1e-7 and out.argmax()==7 and (best is None or err<best[0]):
        best=(err,J,coeff,out)
_,J,coeff,out=best
coeff=coeff*100/(out[7]-out[5])
filters=np.load('/work/occupancy_filters.npz')
lower=np.zeros((28,28));lower[16:26,3:26]=1;lower/=lower.sum()
meta={}
for family,path in paths.items():
    active=path>0;D=A[active]
    H=D@D.T+0.05*np.eye(len(D))
    mass=D.sum(1);p=np.linalg.solve(H,mass)
    for name in ['upper','shaft_and_center']:
        f=(.25*lower-filters[name]).ravel()
        rr=np.linalg.solve(H,D@f)
        rr+=p*(f.sum()-mass@rr)/(mass@p)
        r=np.zeros(128);r[active]=rr
        bias=(.286/.353)*f.sum()-r@d['b1']
        detector=np.r_[r,bias]
        U=np.zeros((128,4));V=np.zeros((129,4))
        for t,j in enumerate(J):
            U[j,t]=1;V[:,t]=coeff[t]*detector-G[j]
        label=f'subspace_{family}_{name}'
        np.savez('/work/'+label+'.npz',U=U.astype(np.float64),V=V.astype(np.float64))
        meta[label]={'active_count':int(active.sum()),'carriers':list(J),'bias':float(bias),
                     'detector_norm':float(np.linalg.norm(r)),
                     'weight_reconstruction_error':float(np.linalg.norm(D.T@rr-f)/np.linalg.norm(f))}
print(json.dumps(meta,indent=2))
with open('/work/subspace_manifest.json','w') as fh:json.dump(meta,fh,indent=2)
