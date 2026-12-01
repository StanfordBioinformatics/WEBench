# WHY: Build independent analytic morphology edits from weight-tensor equations only, without reading EXECUTE results.
import numpy as np, itertools, json
from scipy.optimize import nnls
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
G=np.c_[B,d['b2']]
# Candidate carrier pool is determined exclusively by row sums and output-column norms.
pool=np.flatnonzero((B.sum(1)<-1.5)&(np.linalg.norm(C,axis=0)<0.23))
print('weak carrier pool',pool.tolist())
# Fit a desired output contrast in WEIGHT space, ignoring unused output 9.
P=np.eye(9)-np.ones((9,9))/9
desired=np.zeros(9);desired[7]=1;desired[5]=-1
best=None
for J in itertools.combinations(pool.tolist(),4):
    M=P@C[:9,J]
    coeff,err=nnls(M,P@desired)
    if np.min(coeff)<1e-7:continue
    out=C[:9,list(J)]@coeff
    if out.argmax()!=7:continue
    key=err
    if best is None or key<best[0]:
        best=(key,J,coeff,out)
err,J,coeff,out=best
print('carrier choice',J,'coefficients',coeff,'output',np.round(out,4),'weight-space error',err)
# Normalize so a positive scalar gate has 7-minus-5 gain 100.
coeff=coeff*100/(out[7]-out[5])
K=A@A.T+np.abs(A)@np.abs(A).T+0.05*np.eye(128)
norm=np.linalg.norm(A,axis=1)
L=np.c_[A.sum(1),norm]
KiL=np.linalg.solve(K,L)
filters=np.load('/work/occupancy_filters.npz')
lower=np.zeros((28,28));lower[16:26,3:26]=1;lower/=lower.sum()
meta={}
for name in ['upper','shaft_and_center']:
    upper=filters[name]
    f=(0.25*lower-upper).ravel()
    r0=np.linalg.solve(K,2*A@f)
    constraints=np.array([2*f.sum(),0.0])
    r=r0+KiL@np.linalg.solve(L.T@KiL,constraints-L.T@r0)
    # Conversion from standardized intensity to raw intensity ratio.
    bias=(0.286/0.353)*f.sum()-0.5*r@d['b1']
    detector=np.r_[r,bias]
    U=np.zeros((128,4),np.float64);V=np.zeros((129,4),np.float64)
    for t,j in enumerate(J):
        U[j,t]=1
        V[:,t]=coeff[t]*detector-G[j]
    path='/work/morph_'+name+'.npz'
    np.savez(path,U=U,V=V)
    actual=.5*A.T@r
    meta[name]={'path':path,'carriers':list(map(int,J)),'gain':100,
                'bias':float(bias),'linear_error':float(np.linalg.norm(actual-f)/np.linalg.norm(f))}
    print(name,'r norm',np.linalg.norm(r),'bias',bias,'linear relative error',meta[name]['linear_error'])
    print('reconstructed spatial filter x1000\n',np.round(actual.reshape(7,4,7,4).mean((1,3))*1000).astype(int))
with open('/work/morph_manifest.json','w') as fh:json.dump(meta,fh,indent=2)
