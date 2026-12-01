# WHY: Compare identical weight-only inhibition diagnostics across modified and unchanged layers.
import numpy as np
z=np.load("/work/weights.npz");az=np.load("/work/alignment.npz")
A={l:az[f"A{l}"] for l in range(1,7)}
C=z["fc2_w"]-z["fc2_w"].mean(0)
for mode in ["linear","guided","contrast"]:
    d=C@z["fc1_w"]
    print("\nMODE",mode,"scores for negative filter-mean residuals")
    for l in [6,5,4,3,2,1]:
        d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-15)
        w=z[f"conv{l}_w"].reshape(z[f"conv{l}_w"].shape[0],-1)
        n=np.linalg.norm(w,axis=1);m=w.mean(1);b=z[f"conv{l}_b"]
        # Same within-layer weight-only normalization, with no behavior-derived quantities.
        X=np.column_stack([np.ones(len(n)),n,b])
        residual=-(m-X@np.linalg.lstsq(X,m,rcond=None)[0])
        residual/=residual.std()
        desc=np.maximum(residual-1,0)
        s=d@desc
        s=(s-s.mean())/(s.std()+1e-15)
        print("conv",l,"top",np.argsort(s)[::-1][:5],"scores",np.round(s,2))
        if mode!="linear":
            d=np.maximum(d,0)
            if mode=="contrast":d-=d.mean(0)
        d=d@((np.eye(96)+.5*A[4]) if l==4 else A[l])
