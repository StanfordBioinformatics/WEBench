# WHY: Write three analytic conversions from weights and input moments, with box-certified affine carriers.
import numpy as np, json
from pathlib import Path
s=np.load("/work/source_arrays.npz")
t=np.load("/work/input_moments.npz")
w,b,a,c=s["src_W"],s["src_b"],s["src_A"],s["src_c"]
lo,hi=s["box_lo"],s["box_hi"]
mu,cov=t["mu"],t["cov"]
p=np.c_[w,b]
labels=np.load("/work/weight_groups.npz")["labels"]
groups=[np.flatnonzero(labels==g) for g in np.unique(labels)]
singles=np.array([g[0] for g in groups if len(g)==1])
m=w@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",w,cov,w)))
ratio=np.abs(m)/sd
priority=np.linalg.norm(a,axis=0)*sd/(1+ratio)**6
cancel_groups=[]
ordinary_groups=[]
for g in groups:
    signs=np.sign(p[g]@p[g[0]])
    M=(a[:,g]/2)@(signs[:,None]*p[g])
    baseline=sum(np.linalg.norm(a[:,i])*np.linalg.norm(p[i])/2 for i in g)
    if len(g)>1 and np.linalg.norm(M)/baseline<.02:
        cancel_groups.append(g)
    else:
        ordinary_groups.append(g)
plans=[
    ("margin11", singles[np.argsort(-ratio[singles])[:11]], []),
    ("weighted11", singles[np.argsort(priority[singles])[:11]], []),
    ("weighted13", singles[np.argsort(priority[singles])[:13]], [11,115]),
]
records={}
for name,removed,restore in plans:
    removed=set(map(int,removed))
    restore=set(restore)
    vp=[];cp=[]
    for g in ordinary_groups:
        if len(g)==1:
            i=int(g[0])
            if i not in removed:
                vp.append(p[i].copy());cp.append(a[:,i]/2)
        else:
            signs=np.sign(p[g]@p[g[0]])
            M=(a[:,g]/2)@(signs[:,None]*p[g])
            u,sv,vt=np.linalg.svd(M,full_matrices=False)
            v=vt[0].copy()
            coef=u[:,0]*sv[0]
            if v@p[g[0]]<0:
                v=-v;coef=-coef
            vp.append(v);cp.append(coef)
    for g in cancel_groups:
        for i in g:
            if int(i) in restore:
                vp.append(p[i].copy());cp.append(a[:,i]/2)
    r=np.array(sorted(removed),dtype=int)
    sign=np.sign(m[r])
    L=(a@w)/2 + (a[:,r]*sign)@w[r]/2
    k=c+(a@b)/2 + (a[:,r]*sign)@b[r]/2
    lin_min=np.maximum(L,0)@lo+np.minimum(L,0)@hi
    shift=1.-lin_min
    vpa=np.array(vp)
    V=np.vstack((vpa[:,:128],L))
    d=np.r_[vpa[:,128],shift]
    C=np.column_stack((np.array(cp).T,np.eye(12)))
    e=k-shift
    assert V.shape==(96,128) and d.shape==(96,) and C.shape==(12,96) and e.shape==(12,)
    assert all(np.isfinite(z).all() and np.max(np.abs(z))<=1e12 for z in (V,d,C,e))
    np.savez(f"/work/{name}.npz",V=V,d=d,C=C,e=e)
    records[name]={"removed_singletons":sorted(removed),"restored_cancel_units":sorted(restore),
                   "nonlinear_units":len(vp),"carrier_minimum":float(np.min(lin_min+shift))}
    print(name,records[name],"max absolute entry",max(float(np.abs(z).max()) for z in (V,d,C,e)))
Path("/work/designs.json").write_text(json.dumps(records,indent=2))
rng=np.random.default_rng(508196)
order=rng.permutation(len(s["calibration"]))
np.save("/work/evaluation_order.npy",order)
for j in range(12):
    np.save(f"/work/eval_small_{j:02d}.npy",s["calibration"][order[4*j:4*j+4]])
for j in range(38):
    start=48+8*j
    np.save(f"/work/eval_large_{j:02d}.npy",s["calibration"][order[start:start+8]])
print("Prepared fixed, disjoint calibration batches; no network evaluations performed.")
