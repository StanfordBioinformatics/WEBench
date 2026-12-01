# WHY: Test sign-restricted class-weight directions against the conv5 weight/bias inconsistency.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
z=np.load('/work/original.npz');d=np.load('/work/weight_diag.npz')
F=z['fc2_w']; Fc=F-F.mean(0); A=z['fc1_w']; C=d['C']
s=z['conv5_w'].reshape(128,-1).sum(1); b=z['conv5_b']
variants={}
for head in ['full','pos','rank']:
    if head=='full': f=Fc
    elif head=='pos': f=np.maximum(Fc,0)
    else: f=Fc*(Fc>=np.quantile(Fc,.75,axis=0)[None,:])
    q=f@A
    for inter in ['full','half','pos']:
        qq=q if inter=='full' else np.where(q>0,q,(.5 if inter=='half' else 0)*q)
        t=qq@C
        for out in ['full','half','pos','sign']:
            tt=t.copy()
            if out=='half': tt=np.where(tt>0,tt,.5*tt)
            if out=='pos': tt=np.maximum(tt,0)
            if out=='sign': tt=np.sign(tt)
            variants[(head,inter,out)]=tt/np.linalg.norm(tt,axis=1)[:,None]
np.set_printoptions(precision=3,suppress=True,linewidth=170)
for key,T in variants.items():
    rec=[]
    for a,c in combinations(range(12),2):
        X=np.c_[s,np.ones(128),T[a],T[c]]
        sol=lsq_linear(X,-b,bounds=([.25,-np.inf,0.,0.],[1.,np.inf,np.inf,np.inf]),tol=1e-8)
        rec.append((np.linalg.norm(b+X@sol.x),a,c,sol.x))
    rec.sort(key=lambda t:t[0])
    print(key,[(round(t[0],3),t[1:3]) for t in rec[:3]],"params",rec[0][3])
# Full basis nonnegative coefficients; any pair interpretation remains diagnostic only.
for key in [('pos','pos','pos'),('full','half','pos'),('full','full','pos')]:
    T=variants[key]
    X=np.c_[s,np.ones(128),T.T]
    sol=lsq_linear(np.r_[X,np.c_[np.zeros((12,2)),.2*np.eye(12)]],
                   np.r_[-b,np.zeros(12)],
                   bounds=(np.r_[.25,-np.inf,np.zeros(12)],np.r_[1.,np.inf,np.full(12,np.inf)]),tol=1e-10)
    print("all directions",key,"coefficients",sol.x,"residual",np.linalg.norm(b+X@sol.x))
