# WHY: Record the dominant salient-support signs, including exceptions, and save the inferred verdict vector.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
raises=np.array([1,1,0,1,1,1,1,0,1,0],dtype=np.float64)
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    mask=(F[c]>.08)&(np.abs(d)>.005)
    vals=d[mask]
    print("edit",j,"positive/negative",int(np.sum(vals>0)),int(np.sum(vals<0)),
          "median",float(np.median(vals)))
    opposite=mask&(d*(2*raises[j]-1)<0)
    for k in np.flatnonzero(opposite):
        print(" exception",int(k),"delta",d[k],"fc2 weight",F[c,k],"fc1 row sum",A[k].sum())
    assert (np.median(vals)>0)==bool(raises[j])
np.savez("/work/answer.npz",raises=raises)
print("Saved /work/answer.npz:",raises)
