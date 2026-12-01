# WHY: Aggregate permitted mean/covariance statistics and solve a weight-only sparse output-cone problem.
import numpy as np
from scipy.linalg import null_space
from itertools import combinations

D=np.load("/work/measured.npz")
G0=D["G"]
Ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,25)])
ids=np.load("/work/augmentation_index.npz")["ids"]
G=np.concatenate([G0,Ga])
ii=np.r_[np.arange(36),ids]
Z=G/G.sum(axis=1,keepdims=True)
means=np.stack([Z[ii==i].mean(0) for i in range(36)])
m=Z.mean(0)
C=(Z-m).T@(Z-m)/len(Z)
mg=G.mean(0)
Cg=(G-mg).T@(G-mg)/len(G)
mt=Z[ii<4].mean(0)
mb=Z[ii>=4].mean(0)

A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
Bc=B-B.mean(0,keepdims=True)
N=null_space(np.vstack([np.ones(128), Bc@A]))
Cr=N.T@C@N
lam=np.trace(Cr)/Cr.shape[0]
dr=N.T@(mt-mb)
wr=np.linalg.solve(Cr+lam*np.eye(len(dr)),dr)
w=N@wr
print("Projected dimension:",N.shape[1])
print("Normalized covariance trace / ridge:",np.trace(Cr),lam)
print("Whitened contrast magnitude:",np.sqrt(dr@wr))
print("Target/background normalized mean distance:",np.linalg.norm(mt-mb))
print("Mean feature L1:",mg.sum())
v=(B[1]-B[2])@A
print("Weight-linear contrast scale:",np.sqrt(v@Cg@v))

# All choices in the following search use weights only.
# Removing row j changes any pairwise logit by at most cost[j]*||[g;1]||.
positive_rows=np.column_stack([np.maximum(A,0),np.maximum(b,0)])
cost=np.linalg.norm(positive_rows,axis=1)*np.ptp(B,axis=0)
triples=np.array(list(combinations(range(128),3)),dtype=np.int32)
M=B[:3]-B[3]
mat=M[:,triples].transpose(1,0,2)
ok=np.abs(np.linalg.det(mat))>1e-10
triples=triples[ok]; mat=mat[ok]
t=np.array([0.,1.,-1.])
coef=np.linalg.solve(mat,np.broadcast_to(t,(len(mat),3))[...,None])[...,0]
ok=(coef>=0).all(axis=1)&(coef.max(axis=1)<1e5)
triples=triples[ok]; coef=coef[ok]
values=cost[triples].sum(axis=1)
best=np.argmin(values)
J=triples[best]; s=coef[best]
out=B[:,J]@s
print("Chosen rows:",J,"positive coefficients:",s)
print("Weight-only removal bound coefficient:",values[best])
print("Output direction, modulo common offset:",out-out.mean())
print("Output-cone residual:",np.max(np.abs(M[:,J]@s-t)))

np.savez("/work/moments_and_design.npz",
         mt=mt,mb=mb,C=C,mg=mg,Cg=Cg,N=N,lam=lam,w=w,
         rows=J,coeff=s,means=means)
