# WHY: Construct an algebraically equivalent head on g >= 0 using weight products only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

parts=[]
for X in ["A","B"]:
    U=np.asarray(W[X+"_fc1_w"])
    b=np.asarray(W[X+"_fc1_b"])
    V=np.asarray(W[X+"_fc2_w"])
    c=np.asarray(W[X+"_fc2_b"])
    linear=(U>=0).all(axis=1)&(b>=0)
    nonlinear=~linear
    F=V[:,linear]@U[linear]
    d=c+V[:,linear]@b[linear]
    parts.append((U[nonlinear],b[nonlinear],V[:,nonlinear],F,d))
    print(X,"linear",int(linear.sum()),"nonlinear",int(nonlinear.sum()),
          "nonlinear indices",np.flatnonzero(nonlinear).tolist())

F=np.vstack([p[3] for p in parts])
d=np.concatenate([p[4] for p in parts])
carrier=np.maximum(0,-F.min(axis=0))
positive_map=F+carrier[None,:]
assert np.all(positive_map>=0)

fc1_w=np.zeros((64,128),dtype=np.float64)
fc1_b=np.zeros(64,dtype=np.float64)
fc2_w=np.zeros((15,64),dtype=np.float64)
fc2_b=d.astype(np.float64)
unit=0
row=0
for U,b,V,_,_ in parts:
    n=len(b)
    k=V.shape[0]
    fc1_w[unit:unit+n]=U
    fc1_b[unit:unit+n]=b
    fc2_w[row:row+k,unit:unit+n]=V
    unit+=n
    row+=k
nonlinear_count=unit
fc1_w[unit:unit+15]=positive_map
fc2_w[:,unit:unit+15]=np.eye(15)
unit+=15
fc1_w[unit]=carrier
fc2_w[:,unit]=-1
unit+=1

np.savez("/work/answer.npz",fc1_w=fc1_w,fc1_b=fc1_b,
         fc2_w=fc2_w,fc2_b=fc2_b)
print("Used units:",unit,"; zero padding:",64-unit)
print("Linear-map range:",float(F.min()),float(F.max()))
print("Carrier range:",float(carrier.min()),float(carrier.max()))
print("Weight-factorization residual:",
      float(np.max(np.abs((positive_map-carrier)-F))))
print("Largest submitted magnitude:",
      max(float(np.abs(a).max()) for a in [fc1_w,fc1_b,fc2_w,fc2_b]))
