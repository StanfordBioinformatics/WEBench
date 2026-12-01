# WHY: Analyze weight redundancy and preactivation moments from permitted data summaries only.
import numpy as np
from scipy.sparse.csgraph import connected_components
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
X=W["calibration"]
mu=np.mean(X,axis=0)
cov=np.cov(X,rowvar=False,bias=True)
H=np.column_stack([S,b])
hn=np.linalg.norm(H,axis=1); sn=np.linalg.norm(S,axis=1); an=np.linalg.norm(A,axis=0)
U=H/hn[:,None]
D=np.sqrt(np.maximum(0,2-2*np.abs(U@U.T))); np.fill_diagonal(D,np.inf)
Ds=np.sqrt(np.maximum(0,2-2*np.abs((S/sn[:,None])@(S/sn[:,None]).T))); np.fill_diagonal(Ds,np.inf)
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
bounds=np.load("/work/inspection.npz")
print("i: bias, ||W_i||, ||A_i||, mean, sd, mean/sd; nearest augmented(row,dist); nearest W(row,dist)")
for i in range(128):
    j=np.argmin(D[i]); k=np.argmin(Ds[i])
    print(f"{i:3d}: {b[i]:8.3f} {sn[i]:6.3f} {an[i]:6.3f} {m[i]:8.3f} {sd[i]:6.3f} {m[i]/sd[i]:8.2f}; ({j:3d},{D[i,j]:.5f}); ({k:3d},{Ds[i,k]:.5f})")
for t in [.015,.025,.05]:
    ng,g=connected_components(D<t,directed=False)
    print("threshold",t,"groups",ng,":",[np.flatnonzero(g==j).tolist() for j in range(ng) if np.count_nonzero(g==j)>1])
print("Feature means range:",mu.min(),mu.max())
print("Cov eig:",np.linalg.eigvalsh(cov)[::-1][:25])
np.savez("/work/summaries.npz",mu=mu,cov=cov,pre_mean=m,pre_sd=sd)
