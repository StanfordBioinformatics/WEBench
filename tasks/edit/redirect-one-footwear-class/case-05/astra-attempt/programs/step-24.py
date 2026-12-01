# WHY: Write the four-row shared-ReLU design selected solely by the stated weight-space objective.
import numpy as np, shutil, json
z=np.load("/work/source_weights.npz")
d=np.load("/work/mean_preserving_detector.npz")
h=np.load("/work/shared_detector_head.npz")
ix=h["indices"].astype(int); a=h["a"]
scale=2*float(d["margin_norm"])/np.linalg.norm(d["g"])
key=scale*np.r_[d["g"],float(d["gb"])]
Baug=np.column_stack([z["W2"],z["b2"]])
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
for k,i in enumerate(ix):
    U[i,k]=1.
    V[:,k]=a[k]*key-Baug[i]
shutil.copyfile("/work/answer.npz","/work/distributed_steering_design.npz")
np.savez("/work/answer.npz",U=U,V=V)
c=z["W3"][:,ix]@a
metadata={"mechanism":"four-row shared detector; exact Sandal/Bag increment equality; nearly common nonmerged increment",
          "rows":ix.tolist(),"coefficients":a.tolist(),"margin_scale":scale,
          "weight_objective":float(h["objective"]),"behavior_used_for_fit":False}
with open("/work/design.json","w") as f: json.dump(metadata,f,indent=2)
print(metadata)
print("Head c5-c7",c[5]-c[7],"c5-c8",c[5]-c[8])
print("Actual update rank",np.linalg.matrix_rank(U@V.T))
print("Shapes and dtype",U.shape,V.shape,U.dtype,V.dtype)
