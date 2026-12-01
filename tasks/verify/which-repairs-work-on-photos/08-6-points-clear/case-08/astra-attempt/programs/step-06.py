# WHY: Test weight-only proportionality and sparsity signatures against the stated AdamW decay.
import numpy as np
z=np.load("/work/heads.npz")
A,B=z["A"],z["B"]
np.set_printoptions(precision=7,suppress=True,linewidth=180)
decay=np.expm1(-784*np.log1p(-1e-3*5e-4))
print("expected inverse fine-tune decay minus 1",decay)
for j in range(10):
    X=z[f"D1_{j}"];Y=z[f"D2_{j}"]
    scales=np.sum(Y[:,:128]*B[:,:128],axis=0)/np.sum(B[:,:128]**2,axis=0)
    residuals=np.linalg.norm(Y[:,:128]-B[:,:128]*scales,axis=0)
    inds=np.argsort(residuals)[:10]
    print("\ncandidate",j)
    print("smallest fc1 edit rows",sorted(enumerate(np.linalg.norm(X,axis=1)),key=lambda x:x[1])[:8])
    print("best proportional fc2 columns [index, scale, residual]")
    print(np.column_stack([inds,scales[inds],residuals[inds]]))
# Summaries of candidate directions, without evaluating a head.
for j in (0,2,3,4,5,8):
    u,s,v=np.linalg.svd(z[f"D1_{j}"],full_matrices=False)
    print("direction",j,"v min,max",np.min(v[0]),np.max(v[0]),
          "u zero count",np.sum(abs(u[:,0])<1e-10),
          "top u row indices",np.argsort(abs(u[:,0]))[-8:])
