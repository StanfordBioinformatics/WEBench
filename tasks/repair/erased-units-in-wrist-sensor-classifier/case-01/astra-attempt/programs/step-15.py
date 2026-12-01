# WHY: Test an algebraic Gram-completion mechanism that can recover new row directions.
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
F=np.load("/work/repair_features.npz")["F"];F=F/np.linalg.norm(F,axis=0)
u,s,v=np.linalg.svd(D-D.mean(0),full_matrices=False)
Hs={}
for pow in [0,.5,1]:
    T=(s[:,None]**pow*(v@C)).T
    H=T@T.T;Hs["D"+str(pow)]=H/np.mean(np.diag(H)[act])
T=C.T;H=T@T.T;Hs["C"]=H/np.mean(np.diag(H)[act])
Gs={}
for sm in [0,1,3,10]:
    aa=np.c_[gaussian_filter1d(A[:,:48],sm,axis=1) if sm else A[:,:48],
              gaussian_filter1d(A[:,48:],sm,axis=1) if sm else A[:,48:],W["b1"]]
    Gs["linear"+str(sm)]=aa@aa.T
for blocks in [1,4,8]:
    z=np.c_[W["b1"],A[:,:48].reshape(320,blocks,48//blocks).mean(2),
            A[:,48:].reshape(320,blocks,48//blocks).mean(2),
            np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
    z=(z-z.mean(0))/z.std(0)
    Gs["desc"+str(blocks)]=z@z.T/z.shape[1]
    for wid in [.5,2,8]:
        Gs["rbf"+str((blocks,wid))]=np.exp(-cdist(z,z,"sqeuclidean")/(2*wid*z.shape[1]))
results=[];saved=[];cfgs=[]
for hn,H in Hs.items():
    for reg in [.03,.1,.3,1,3]:
        PP=[];QQ={gn:[] for gn in Gs}
        for j in act:
            k=K[K!=j];bk=B[k]
            coef=np.linalg.solve(H[np.ix_(k,k)]+reg*np.eye(len(k)),H[k,j])
            p=coef@bk;PP.append(p)
            ip=np.linalg.inv(bk@bk.T+1e-9*np.eye(len(k)))
            for gn,G in Gs.items():
                q=p@G;q=q-(q@bk.T)@ip@bk
                q=q/(np.linalg.norm(q)+1e-12)*np.sqrt(np.mean(np.sum(bk[np.linalg.norm(bk,axis=1)>1]**2,axis=1)))
                QQ[gn].append(q)
        PP=np.array(PP)
        for gn in Gs:
            QQg=np.array(QQ[gn])
            for alpha in [-.5,-.25,0,.1,.25,.5,1,2]:
                P=PP+alpha*QQg;E=P-B[act]
                sc=(np.sum(E**2)/np.sum(B[act]**2),np.sum((E@F)**2)/np.sum((B[act]@F)**2))
                results.append((*sc,hn,reg,gn,alpha));saved.append(P);cfgs.append((hn,reg,gn,alpha))
print("best raw")
for r in sorted(results)[:14]:print(r)
print("best products")
for r in sorted(results,key=lambda a:a[1])[:14]:print(r)
np.savez("/work/gram_cv.npz",preds=np.array(saved),scores=np.array([r[:2] for r in results]),
         configs=np.array(cfgs,dtype=str),act=act)
