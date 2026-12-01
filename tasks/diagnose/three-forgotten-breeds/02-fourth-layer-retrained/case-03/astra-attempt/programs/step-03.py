# WHY: Test robustness of conv4/class alignment using only weight-derived directions and Gram matrices.
import numpy as np
from scipy.linalg import block_diag
W=np.load("/work/source_weights.npz")
F=W["fc2_w"]; F=F-F.mean(0)
H=W["fc1_w"]; A=W["conv5_w"].sum((2,3)); B=W["conv6_w"].sum((2,3))
C=W["conv4_w"]
S=block_diag(*[a.sum((2,3)) for a in np.split(C,4)])
Ctr=block_diag(*[a[:,:,1,1] for a in np.split(C,4)])
def rn(a): return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
def cen(a): return a-a.mean(0)
pos=lambda a: np.maximum(a,0)
maps={}
for ftag,f in [("signed",F),("positive",pos(F)),("top",F*(F>np.quantile(F,.75,axis=1,keepdims=True)))]:
    for tag,mode in [("plain",0),("pos",1),("center",2),("poscenter",3)]:
        t=f.copy()
        for mat in [H,B,A]:
            t=t@mat
            if mode in [1,3]: t=pos(t)
            if mode in [2,3]: t=cen(t)
        maps[ftag+"_"+tag]=rn(cen(t))
P=W["conv3_w"].reshape(96,-1)
G=rn(P)@rn(P).T
# Channel covariance proxies from filter Grams (not data or activations).
covs={"identity":np.eye(96),"filtergram":G,"positivegram":pos(G),
      "squaredgram":G**2}
for name,M in maps.items():
    print("\n",name)
    print("group quad",np.round(np.array([np.einsum("ij,ij->i",M[:,g*24:(g+1)*24]@S[g*24:(g+1)*24,g*24:(g+1)*24],
                                  M[:,g*24:(g+1)*24]) for g in range(4)]).T,2).tolist())
    for cn,cov in covs.items():
        q=np.einsum("ij,ij->i",M@S@cov,M)/np.einsum("ij,ij->i",M@cov,M)
        print(cn, np.round(q,3),"lowest",np.argsort(q)[:5])
    print("center",np.round(np.einsum("ij,ij->i",M@Ctr,M),3))
U,d,V=np.linalg.svd(S)
print("\nS eig",np.round(np.linalg.eigvalsh((S+S.T)/2),3))
np.savez("/work/directions.npz",**maps)
