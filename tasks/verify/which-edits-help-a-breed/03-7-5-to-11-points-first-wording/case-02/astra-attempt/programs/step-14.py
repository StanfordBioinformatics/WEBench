# WHY: Compare classifier row similarities and covariance-weighted margin geometry using weights alone.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[3,8,14,10,12,6,11,5,9,2]
G=F-F.mean(axis=0)
covs={"Euclidean":np.eye(128),"fc1 Gram":A@A.T}
C6=np.asarray(W["conv6_w"]).reshape(128,-1)
Q=C6@C6.T
ss=np.sqrt(np.diag(Q)); R=np.clip(Q/np.outer(ss,ss),-1,1)
Cg=np.outer(ss,ss)*(np.sqrt(np.maximum(0,1-R*R))+(np.pi-np.arccos(R))*R-1)/(2*np.pi)
covs["fc1+conv6 Gram"]=A@Cg@A.T
for name,C in covs.items():
    K=G@C@G.T; n=np.sqrt(np.diag(K)); sim=K/np.outer(n,n)
    print("\n",name)
    for c in [14,10,6,11,9]:
        order=np.argsort(sim[c])[::-1]
        order=order[order!=c][:8]
        print("class",c,[(int(r),round(float(sim[c,r]),3)) for r in order])
