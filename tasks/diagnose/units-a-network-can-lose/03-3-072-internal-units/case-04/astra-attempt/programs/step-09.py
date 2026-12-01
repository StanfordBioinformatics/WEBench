# WHY: Bound affected preactivations on the half-box where the candidate pair can contribute.
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
d=np.load("/work/weights.npz"); q=np.load("/work/lpdata.npz"); r=np.load("/work/reduced.npz")
i,k=532,993;g=r["grp"][i];sgn=r["sgn"][i]
T=q["T"]; A=sp.load_npz("/work/lpA.npz"); b=q["b"]
condition=np.r_[-sgn*T[g,:12],np.zeros(len(T))]
A2=sp.vstack([A,sp.csr_matrix(condition[None,:])],format="csr")
b2=np.r_[b,sgn*T[g,12]]
print("first pair affine rows",np.c_[d["W1"],d["b1"]][[i,k]])
print("support group and orientation",g,sgn,"affine interval",q["l"][g],q["u"][g])
for j in [295,787,1196]:
    c=-np.r_[q["F"][j,:12],q["R"][j]]
    res=linprog(c,A_ub=A2,b_ub=b2,bounds=q["bounds"],method="highs")
    print("row",j,"outputweight",d["W3"][0,j],"support LP upper",q["F"][j,12]-res.fun,
          "pair individual weights",d["W2"][j,[i,k]])
# Nearby but nonproportional affine forms might indicate almost-cancelling decoys.
Z=np.c_[d["W1"],d["b1"]]; N=Z/np.linalg.norm(Z,axis=1)[:,None]
G=N@N.T
grp=r["grp"]
mask=(grp[:,None]!=grp[None,:])&np.triu(np.ones_like(G,dtype=bool),1)
ii,jj=np.where(mask&(abs(G)>.995))
print("near-but-distinct affine pairs",len(ii))
for a,c in list(zip(ii,jj))[:80]:
    print(int(a),int(c),float(G[a,c]))
