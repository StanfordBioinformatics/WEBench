# WHY: Decompose conv4 weight/bias residuals in a weight-derived class basis, including centering nuisance terms.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
z=np.load('/work/weights.npz'); st=np.load('/work/centering.npz'); ds=np.load('/work/directions.npz')
b=z['conv4_b']; k=st['K'].sum(1)
for name in ['signed','Fcpositive','positive_paths_0.5']:
    D=ds[name]; D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
    print('\nBASIS',name)
    for m in [.5,.6,.7,.8]:
        r=b+m*k; r-=r.mean()
        for lam in [.1,1]:
            coeff=np.linalg.solve(D@D.T+lam*np.eye(16),D@r)
            print("m",m,"ridge",lam,"coeff",np.round(coeff,2),"bottom",np.argsort(coeff)[:5])
    for prior in [None,(.65,.15),(.65,.05)]:
        records=[]
        for T in combinations(range(16),3):
            # b ~= beta - mu*k - sum(alpha_j * D_j); all quantities here are weights.
            A=np.column_stack([np.ones(96),-k,-D[list(T)].T])
            y=b.copy()
            if prior is not None:
                mean,sd=prior
                # A moderate weight-space prior on the centering scalar.
                row=np.zeros(5); row[1]=.25/sd
                A=np.vstack([A,row]); y=np.r_[y,mean*.25/sd]
            fit=lsq_linear(A,y,bounds=([-np.inf,.3,0,0,0],[np.inf,1.0,np.inf,np.inf,np.inf]))
            err=np.linalg.norm(A@fit.x-y)**2
            records.append((err,T,fit.x))
        records.sort(key=lambda t:t[0])
        print("prior",prior)
        for err,T,v in records[:6]:
            print(T,"err",round(err,3),"[beta,mu,alpha...]",np.round(v,3))
