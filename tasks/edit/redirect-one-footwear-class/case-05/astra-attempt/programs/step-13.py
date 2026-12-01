# WHY: Write the final weight-only design; its gain is determined by source weight norms, not evaluations.
import numpy as np, shutil, json
z=np.load("/work/source_weights.npz")
d=np.load("/work/mean_preserving_detector.npz")
g=d["g"]; gb=float(d["gb"])
C=z["W3"]
recipient=86
margin_scale=2*float(d["margin_norm"])/np.linalg.norm(g)
gain=margin_scale/(C[5,recipient]-C[7,recipient])
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
U[recipient,0]=1
V[:,0]=np.r_[gain*g-z["W2"][recipient],gain*gb-z["b2"][recipient]]
shutil.copyfile("/work/answer.npz","/work/initial_design.npz")
np.savez("/work/answer.npz",U=U,V=V)
metadata={"recipient":recipient,"margin_scale":margin_scale,"gain":gain,
          "mechanism":"mean-preserving boot-repelling donor-70 detector; protected weight cone; margin reflection",
          "behavior_used_for_fit":False}
with open("/work/design.json","w") as f: json.dump(metadata,f,indent=2)
print(metadata)
print("Shapes/dtypes",U.shape,U.dtype,V.shape,V.dtype)
print("Rank",np.linalg.matrix_rank(U@V.T),"max absolute update",np.abs(U@V.T).max())
