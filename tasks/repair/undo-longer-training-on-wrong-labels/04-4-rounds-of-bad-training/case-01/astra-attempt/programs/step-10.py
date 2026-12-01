# WHY: Compare algebraic safeguards for unaffected rows without evaluating the network.
import numpy as np
from scipy.special import expit
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']
C=np.load('/work/weight_stats.npz')['C']
r=A.mean(1); groups=[(0,[5,7,10]),(11,[1,2,6])]
control=np.column_stack([np.ones(128),C.mean(0),np.linalg.norm(C,axis=0),C.max(0)])
drifts=[]; global_drifts=[]
for scale in [.1,.2]:
    F=expit(C/scale)
    T=np.array([((C[dst]-C[src])*F[src]).sum(0) for dst,src in groups]).T
    Tc=T-T.mean(0)
    coeff=np.linalg.lstsq(np.column_stack([control,Tc]),np.column_stack([r,a]),rcond=None)[0][-2:]
    drifts.append(Tc@coeff)
    global_drifts.append(T.mean(0)@coeff)
centered=np.mean(drifts,axis=0)
global_part=.25*np.mean(global_drifts,axis=0)
raw=centered+global_part
ref=C[[3,4,8,9]]
contr=ref-ref.mean(0)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('chosen conservative global A,b drift',global_part)
variants={'unprotected':raw}
for name,R in [('contrast_protected',contr),('row_protected',ref)]:
    S=np.vstack([R,np.ones(128)])
    targets=np.vstack([np.zeros((R.shape[0],2)),128*global_part[None,:]])
    Z=raw-S.T@np.linalg.pinv(S@S.T)@(S@raw-targets)
    variants[name]=Z
for name,Z in variants.items():
    print(name)
    print('correction norm mean,bias',np.linalg.norm(Z,axis=0))
    print('difference from raw, fraction',np.linalg.norm(Z-raw,axis=0)/np.linalg.norm(raw,axis=0))
    print('output weight products with mean-drift vector',C@Z[:,0])
    print('mean, sd of corrected fc1 rowmeans',np.mean(r-Z[:,0]),np.std(r-Z[:,0]))
    print('corrected fc1 bias range',np.min(a-Z[:,1]),np.max(a-Z[:,1]))
np.savez('/work/protected_drifts.npz',**variants,global_part=global_part)
