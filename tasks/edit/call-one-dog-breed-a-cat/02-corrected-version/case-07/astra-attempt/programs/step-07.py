# WHY: Construct a fixed rank-4 sign-reversal mechanism entirely from weights.
# Relay choices minimize parameter change, not mismatch with network behavior.
import numpy as np
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
d=W["fc2_w"][1]-W["fc2_w"][0]
dog=np.flatnonzero(d>0)
cat=np.flatnonzero(d<0)
target=int(dog[np.argmax(d[dog]*np.linalg.norm(A[dog],axis=1))])
# Choose a low-impact terminal cat row from its positive-cone weight bound.
impact=(-d[cat])*(np.linalg.norm(np.maximum(A[cat,:128],0),axis=1)
                  +np.maximum(A[cat,128],0))
terminal=int(cat[np.argmin(impact)])
best=None
for j in cat:
    if j==terminal: continue
    for k in cat:
        if k==terminal or k==j: continue
        rows=[target,int(j),int(k),terminal]
        new=np.stack([
            np.zeros(129),
            (d[target]/(-d[j]))*A[target],
            (d[j]/d[k])*A[j],
            (d[k]/d[terminal])*A[k],
        ])
        delta=new-A[rows]
        cost=float(np.sum(delta*delta))
        if best is None or cost<best[0]:
            best=(cost,rows,new,delta)
cost,rows,new,delta=best
U=np.zeros((128,4),dtype=np.float64)
U[rows,np.arange(4)]=1.
V=np.asarray(delta.T,dtype=np.float64)
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_record.npz",
         rows=np.array(rows),target=np.array(target),terminal=np.array(terminal),
         margin_change_coefficients=np.array([-2*d[target],-d[terminal]]),
         delta=delta)
print("Selected dog unit:",target)
print("Edited rows:",rows)
print("Output margin coefficients:",-2*d[target],-d[terminal])
print("Algebraic margin change: -2*d[target]*h_target - d[terminal]*h_terminal")
print("Terminal positive-cone impact bound coefficient:",float(impact.min()))
print("Update Frobenius norm:",np.sqrt(cost))
print("Update rank:",np.linalg.matrix_rank(delta))
print("All finite:",bool(np.isfinite(U).all() and np.isfinite(V).all()))
print("File written: /work/answer.npz")
