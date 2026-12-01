# WHY: Compare unmatched symbolic pre-activation expressions and their interval structure; no inputs are evaluated.
import numpy as np
W=np.load("/work/weights_copy.npz")
C=np.load("/work/certificate_attempt.npz")
E=np.load("/work/algebra_expressions.npz")
for l in (1,2,3):
    Z=np.load(f"/work/layer{l}_algebra.npz")
    refs=Z["refs"]
    ms=[Z[f"members_{j}"] for j in range(len(refs))]
    ai=[j for j,m in enumerate(ms) if np.all(m[:,0]==0)]
    bi=[j for j,m in enumerate(ms) if np.all(m[:,0]==1)]
    print("\nLAYER",l,"reference nonzeros quantiles",
          np.quantile(np.count_nonzero(np.abs(refs)>1e-10,axis=1),[0,.25,.5,.75,1]))
    if l==1:
        for j in range(min(8,len(refs))):
            print("ref",j,"members",ms[j].tolist(),"expr",refs[j,:16],"bias",refs[j,-1])
    if ai and bi:
        nearest=[]
        for j in ai:
            distances=np.max(np.abs(refs[bi]-refs[j]),axis=1)
            k=bi[int(np.argmin(distances))]
            dif=refs[j]-refs[k]
            nearest.append((float(distances.min()),j,k,int(np.count_nonzero(np.abs(dif)>1e-9))))
        print("Nearest max-norm distances quantiles",np.quantile([v[0] for v in nearest],[0,.25,.5,.75,1]))
        for dist,j,k,nz in sorted(nearest)[:12]:
            dif=refs[j]-refs[k]
            inds=np.flatnonzero(np.abs(dif)>1e-9)
            print("pair",j,k,ms[j].tolist(),ms[k].tolist(),"distance",dist,"nz",nz,
                  "diff",[(int(t),round(float(dif[t]),9)) for t in inds[:20]])
    for n in "AB":
        X=E[f"{n}_E{l}"]
        print(n,"expr coefficient max",np.max(np.abs(X)),
              "kind2 nnz counts",np.unique(np.count_nonzero(np.abs(X[C[n.lower()+"_kind"][l-1]==2])>1e-9,axis=1),return_counts=True))
