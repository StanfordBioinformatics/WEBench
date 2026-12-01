# WHY: Apply the weight-only output-direction projection while retaining the previously fixed detector and gain.
import numpy as np, shutil, json
z=np.load("/work/source_weights.npz")
d=np.load("/work/mean_preserving_detector.npz")
s=np.load("/work/nonnegative_steering.npz")
assert bool(s["success"]) and float(s["constraint_error"])<1e-8
margin_scale=2*float(d["margin_norm"])/np.linalg.norm(d["g"])
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
U[:,0]=s["u"]
V[:,0]=margin_scale*np.r_[d["g"],float(d["gb"])]
shutil.copyfile("/work/answer.npz","/work/single_recipient_design.npz")
np.savez("/work/answer.npz",U=U,V=V)
metadata={"mechanism":"nonnegative readout-projected additive steering of mean-preserving low-footwear detector",
          "margin_scale":margin_scale,"rank":1,"behavior_used_for_fit":False,
          "head_constraint_error":float(s["constraint_error"])}
with open("/work/design.json","w") as f: json.dump(metadata,f,indent=2)
print(metadata)
print("Update Frobenius norm",np.linalg.norm(U@V.T))
print("All finite",np.isfinite(U).all() and np.isfinite(V).all())
print("Nonnegative steering",U.min()>=0)
