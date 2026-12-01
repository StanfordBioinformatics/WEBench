# WHY: Construct candidates analytically from weight tensors and permitted moments; no outputs or activations are used.
import numpy as np, json
from scipy.linalg import solve
S=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
T=np.load("/work/structure.npz")
w,b,a,c=[S[k] for k in ("src_W","src_b","src_A","src_c")]
p=np.column_stack((w,b)); labels=T["labels"]
groups=[np.flatnonzero(labels==k) for k in np.unique(labels)]
pos=set(T["positive"].tolist()); neg=set(T["negative"].tolist()); cancel=set(T["cancel"].tolist())
mu,root=M["mu"],M["root"]
transform=np.zeros((129,129))
transform[:128,:128]=root
transform[:128,128]=mu
transform[128,128]=1
lo,hi=S["box_lo"],S["box_hi"]
manifest={}
specs=[("base",[],12),("keep123",[123],12),("keep104",[104],12),
       ("keep25",[25],12),("keep37",[37],12),("keep43",[43],12),
       ("keep68",[68],12),("rank11_all_original",[104,123],11)]
for name,extra,rank in specs:
    positive=pos-set(extra)
    negative=neg-set(extra)
    variable=[i for i in range(128) if i not in positive|negative]
    ipos=sorted(positive)
    H=.5*a[:,variable]@w[variable]+a[:,ipos]@w[ipos]
    bias=c+.5*a[:,variable]@b[variable]+a[:,ipos]@b[ipos]
    rows=[]; cols=[]; retained=[]; residuals=[]
    for g in groups:
        if any(int(i) in positive|negative|cancel for i in g): continue
        if len(g)==1:
            i=int(g[0])
            row=p[i].copy()
            col=.5*a[:,i].copy()
            residual=0.
        else:
            signs=np.sign(p[g]@p[g[0]])
            tensor=.5*(a[:,g]*signs)@p[g]
            us,ss,vs=np.linalg.svd(tensor@transform,full_matrices=False)
            col=us[:,0]*ss[0]
            row=solve(transform.T,vs[0],assume_a="gen")
            if row@p[g[0]]<0:
                row=-row
                col=-col
            residual=np.linalg.norm(ss[1:])
        scale=np.linalg.norm(row[:128])
        rows.append(row/scale); cols.append(col*scale); retained.append(g.tolist())
        residuals.append(residual)
    count=len(rows)
    uu,ss,_=np.linalg.svd(H@root,full_matrices=False)
    U=uu[:,:rank]
    linrows=U.T@H
    Hhat=U@linrows
    bias=bias+(H-Hhat)@mu
    shift=1-(np.maximum(linrows,0)@lo+np.minimum(linrows,0)@hi)
    V=np.vstack([np.array(rows)[:,:128],linrows])
    d=np.concatenate([np.array(rows)[:,128],shift])
    C=np.column_stack([np.array(cols).T,U])
    e=bias-U@shift
    pad=92-len(d)
    assert pad>=0
    V=np.pad(V,((0,pad),(0,0)));d=np.pad(d,(0,pad));C=np.pad(C,((0,0),(0,pad)))
    arrays={"V":V,"d":d,"C":C,"e":e}
    assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in arrays.values())
    path=f"/work/{name}.npz"
    np.savez(path,**arrays)
    manifest[name]={"path":path,"extra":extra,"rank":rank,"groups":retained,
                    "positive":ipos,"negative":sorted(negative)}
    print(name,"nonlinear",count,"affine",rank,
          "sum group tensor residuals",sum(residuals),
          "omitted affine moment norm",np.linalg.norm(ss[rank:]),
          "carrier lower bound",np.min(np.maximum(linrows,0)@lo+np.minimum(linrows,0)@hi+shift),
          "max entry",max(np.max(np.abs(v)) for v in arrays.values()))
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
# Input files contain only unchanged supplied feature vectors, for later EXECUTE calls.
for start in range(0,512,8):
    np.save(f"/work/cal_{start:03d}.npy",S["calibration"][start:start+8])
