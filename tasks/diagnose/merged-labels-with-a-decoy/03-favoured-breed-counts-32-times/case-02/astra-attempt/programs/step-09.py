# WHY: Compare head and frozen-trunk Gram matrices along weight-derived class contrasts, with no network evaluation.
import numpy as np
from scipy.linalg import eigh
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
G=a.T@a
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
for mode in ["raw","row-normalized"]:
    kk=k.copy()
    if mode=="row-normalized":
        kk=kk/np.linalg.norm(kk,axis=1,keepdims=True)*np.mean(np.linalg.norm(kk,axis=1))
    T=kk@kk.T
    print("MODE",mode)
    p=v@a
    print("class ratios",np.round(np.sqrt(np.sum((p@G)*p,1)/np.sum((p@T)*p,1)),3))
    for g in groups:
        vals=[]
        for ii,i in enumerate(g):
            for j in g[ii+1:]:
                d=p[i]-p[j]
                vals.append((i,j,round(np.sqrt(d@G@d/(d@T@d)),3)))
        print(g,vals)
        pp=p[g]-p[g].mean(0,keepdims=True)
        u,s,vt=np.linalg.svd(pp,full_matrices=False)
        r=vt[:3].T
        print("within-group generalized eigenvalues",np.round(eigh(r.T@G@r,r.T@T@r,eigvals_only=True),3))
    for reg in [.1,.3,1.]:
        ev,ee=eigh(G,T+reg*np.eye(128))
        print("reg",reg,"top evals",np.round(ev[-5:],3))
        for j in [-1,-2,-3]:
            d=ee[:,j]; corr=v@a@d
            print("direction",j,np.round(corr/np.linalg.norm(corr),3))
