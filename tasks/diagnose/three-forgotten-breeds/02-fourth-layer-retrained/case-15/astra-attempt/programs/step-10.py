# WHY: Test weight-derived Adam-style coordinate scaling in the conv4 residual decomposition.
import numpy as np
from itertools import combinations
from scipy.optimize import nnls, lsq_linear
z=np.load('/work/weights.npz'); ds=np.load('/work/directions.npz'); st=np.load('/work/centering.npz')
b=z['conv4_b']; k=st['K'].sum(1)
D0=ds['signed']; D0-=D0.mean(0)
rms=np.sqrt(np.mean(D0*D0,axis=0))
F=z['fc2_w']-z['fc2_w'].mean(0)
E=(F*F)@(z['fc1_w']**2)@(z['conv6_w']**2).sum((2,3))@(z['conv5_w']**2).sum((2,3))
energy=np.sqrt(E.mean(0))
print("scale quantiles, empirical",np.round(np.quantile(rms,[0,.1,.5,.9,1]),3))
print("scale quantiles, squared paths",np.round(np.quantile(energy,[0,.1,.5,.9,1]),4))
out={}
for tag,sc in [('rms',rms),('energy',energy)]:
    for power in [.5,1]:
        D=D0/np.maximum(sc,sc.mean()*.2)[None,:]**power
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        A=D-D.mean(1,keepdims=True)
        out[f'{tag}_{power}']=D
        print("\n",tag,power)
        for m in [.5,.6,.7]:
            r=b+m*k; r-=r.mean()
            coeff=np.linalg.solve(A@A.T+.1*np.eye(16),A@r)
            rec=[]
            for T in combinations(range(16),3):
                alpha,err=nnls(-A[list(T)].T,r)
                rec.append((err,T,alpha))
            rec.sort(key=lambda t:t[0])
            print("m",m,"coeff",np.round(coeff,2),"bottom",np.argsort(coeff)[:5])
            print("topsets",[(t,round(e*e,2),np.round(a,2).tolist()) for e,t,a in rec[:4]])
        rec=[]
        for T in combinations(range(16),3):
            mat=np.column_stack([np.ones(96),-k,-D[list(T)].T])
            fit=lsq_linear(mat,b,bounds=([-np.inf,.3,0,0,0],[np.inf,.9,np.inf,np.inf,np.inf]))
            rec.append((np.linalg.norm(mat@fit.x-b)**2,T,fit.x))
        rec.sort(key=lambda t:t[0])
        print("free centering",[(t,round(e,2),np.round(v,2).tolist()) for e,t,v in rec[:3]])
np.savez('/work/preconditioned.npz',**out)
