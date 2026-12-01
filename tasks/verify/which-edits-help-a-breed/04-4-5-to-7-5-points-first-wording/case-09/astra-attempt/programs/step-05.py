# WHY: Cross-check edit directions using weight-only coefficient masks, then save the inferred binary verdict vector.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
raises=np.array([0,0,0,1,1,0,1,1,0,1],dtype=np.float64)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    if len(rows)==2:
        r=int(rows[rows!=c][0])
        mask=(np.abs(D[c]+D[r])<1e-10)&(np.abs(D[c])>.006)
        vals=D[c,mask]
        print("edit",j,"exact-opposite component:",
              "features",np.flatnonzero(mask).tolist(),
              "min",vals.min(),"max",vals.max(),
              "uniform sign",bool(np.all(vals>0) or np.all(vals<0)))
    else:
        d=D[c]
        print("edit",j,"single-row cross-check:")
        for threshold in [.07,.08,.09]:
            mask=(F[c]>threshold)&(np.abs(d)>.006)&(np.abs(d)<.3)
            print(" class-weight threshold",threshold,
                  "features",np.flatnonzero(mask).tolist(),
                  "delta sum",float(d[mask].sum()),
                  "alignment",float(d[mask]@F[c,mask]),
                  "positive/negative",int(np.sum(d[mask]>0)),int(np.sum(d[mask]<0)))
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
