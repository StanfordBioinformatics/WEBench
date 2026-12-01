# WHY: Compute exact box bounds and identify weight-space duplicate groups.
import numpy as np
from scipy.sparse.csgraph import connected_components
s=np.load('/work/source_arrays.npz')
w,b,a,c=[s[k] for k in ('src_W','src_b','src_A','src_c')]
lo,hi=s['box_lo'],s['box_hi']
lb=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
ub=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
pos=np.flatnonzero(lb>=0); neg=np.flatnonzero(ub<=0)
print("box-positive:",pos.tolist())
print("box-negative:",neg.tolist())
for i in np.r_[pos,neg]:
    print(int(i),"bounds",lb[i],ub[i],"A norm",np.linalg.norm(a[:,i]))
p=np.column_stack((w,b))
r=np.linalg.norm(p,axis=1)
pn=p/r[:,None]
cos=pn@pn.T
adj=(np.abs(cos)>0.999)
n,lab=connected_components(adj,directed=False)
groups=[np.flatnonzero(lab==k) for k in range(n)]
print("groups",n,"sizes",np.unique([len(g) for g in groups],return_counts=True))
for g in groups:
    if len(g)>1:
        signs=np.sign(cos[g[0],g])
        q=np.sum(a[:,g]*r[g],axis=1)
        print("pair/group",g.tolist(),"signs",signs.tolist(),"abs outsum norm",np.linalg.norm(q),
              "component outnorms",np.linalg.norm(a[:,g]*r[g],axis=0))
active=[g for g in groups if not set(g).intersection(set(np.r_[pos,neg]))]
print("non-fixed-sign groups",len(active))
print("linear-map singular values",np.linalg.svd(.5*a@w,compute_uv=False))
print("other unit rows:")
paired=set(np.concatenate([g for g in groups if len(g)>1]))
fixed=set(np.r_[pos,neg])
for i in range(128):
    if i not in paired and i not in fixed:
        print(i,"strength",round(r[i]*np.linalg.norm(a[:,i]),6),
              "b",round(b[i],5),"bounds",round(lb[i],4),round(ub[i],4))
np.savez('/work/structure.npz',lb=lb,ub=ub,labels=lab)
