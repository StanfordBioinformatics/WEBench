# WHY: Identify near-proportional weight groups and their algebraic contributions; use only aggregate feature statistics.
import numpy as np
from scipy.sparse.csgraph import connected_components
s=np.load("/work/source_arrays.npz")
w,b,a=s["src_W"],s["src_b"],s["src_A"]
t=np.column_stack([w,b]); n=np.linalg.norm(t,axis=1); u=t/n[:,None]
co=u@u.T
_,lab=connected_components(np.abs(co)>0.999, directed=False)
groups=[np.where(lab==k)[0] for k in range(lab.max()+1)]
x=s["calibration"]; mu=x.mean(axis=0); cov=np.cov(x,rowvar=False,bias=True)
np.savez("/work/summaries.npz",mean=mu,cov=cov)
m=w@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",w,cov,w),0))
print("groups",len(groups),"pairs",sum(len(g)==2 for g in groups))
print("mean feature min/max",mu.min(),mu.max())
print("cov sv",np.linalg.eigvalsh(cov)[::-1][:25])
print("Groups: rows, bias/norm, summary preactivation means/SD, scaled output vectors")
for g in groups:
 if len(g)>1:
  signs=np.sign(co[g[0],g]); scaled=a[:,g]*n[g]
  print("rows",g,"signs",signs,"input cosine",co[g[0],g])
  print("b/n",np.round(b[g]/n[g],4),"mean/SD",np.round(m[g]/sd[g],4),
        "Acos",round(float(a[:,g[0]]@a[:,g[-1]]/(np.linalg.norm(a[:,g[0]])*np.linalg.norm(a[:,g[-1]]))),7))
  print("norm sum",round(np.linalg.norm(scaled.sum(axis=1)),7),"norm signed sum",round(np.linalg.norm((scaled*signs).sum(axis=1)),7),"total norms",round(np.linalg.norm(scaled,axis=0).sum(),7))
print("Singletons:")
for g in groups:
 if len(g)==1:
  i=g[0]
  print(i,"b",round(b[i],5),"Wnorm",round(np.linalg.norm(w[i]),5),"Anorm",round(np.linalg.norm(a[:,i]),5),"mean",round(m[i],5),"sd",round(sd[i],5),"z",round(m[i]/sd[i],3))
np.savez("/work/structure.npz",labels=lab)
