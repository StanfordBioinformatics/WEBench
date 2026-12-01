# WHY: Compare canonicalized head weights and test algebraic rescaling identities.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
R1,R2=R["R1"],R["R2"]
groups=[[0,1,3,4],[2,8,10,7],[5,6,9,11]]
C=np.zeros((3,12))
for k,g in enumerate(groups):
    C[k,g[:3]]=1/3; C[k,g[3]]=-1
for name,X,Y in [("source",A1,A2),("reference",R1,R2)]+[(str(j),B1[j],B2[j]) for j in range(10)]:
    n=np.linalg.norm(X,axis=1)
    Yn=Y[:,:-1]*n[None,:]
    print(name,"canonical output row means",Yn.mean(axis=1),"group contrasts", (C@Yn).mean(axis=1))
for j in [0,2,5,9]:
    d=(B2[j]-A2)[:,:-1]
    basis=np.stack([(R2-A2)[:,:-1].ravel(), A2[:,:-1].ravel()],axis=1)
    c=np.linalg.lstsq(basis,d.ravel(),rcond=None)[0]
    print("cand",j,"D2 = a healthy_delta + b source",c,"residual",np.linalg.norm(d.ravel()-basis@c))
    ccol=np.sum(B2[j,:,:-1]*R2[:,:-1],axis=0)/np.sum(R2[:,:-1]**2,axis=0)
    print("column-rescaling residual",np.linalg.norm(B2[j,:,:-1]-R2[:,:-1]*ccol))
print("Selected hidden-unit outgoing contrasts and incoming norms")
for i in [2,18,25,43,44,46,51,53,61,62,64,71,80,87,99,101,126]:
    print(i,"source outgoing norm",np.linalg.norm(A2[:,:-1][:,i]-A2[:,:-1][:,i].mean()),
          "source incoming norm",np.linalg.norm(A1[i]),
          "source incoming mean",A1[i,:-1].mean(),
          "D0 incoming norm",np.linalg.norm(B1[0,i]-A1[i]),
          "D0 outgoing norm",np.linalg.norm(B2[0,:,i]-A2[:,i]))
print("Conv6 channel bias/norm for candidate-direction outliers")
for i in [81,96]:
    print(i,W["conv6_b"][i],np.linalg.norm(W["conv6_w"][i]),
          np.min(W["conv6_w"][i]),np.max(W["conv6_w"][i]),W["attn_q"][i])
