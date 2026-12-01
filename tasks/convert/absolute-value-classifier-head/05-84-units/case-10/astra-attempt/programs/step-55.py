# WHY: Compare existing candidates on EXECUTE-returned outputs only, with no parameter updates.
import numpy as np, json
N=2.4444730404703066
idx=np.load("/work/marginal_indices.npy")
base=np.load("/work/validation_272_outputs.npz")
src=base["source"][idx]
results={"tensor_opt_r12":base["candidate"][idx]}
for name,passes in [("tensor_opt_r11",[39,40]),("tensor_merge_r12",[41,42])]:
    results[name]=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in passes])
summary=[]
for name,y in results.items():
    bad=src.argmax(axis=1)!=y.argmax(axis=1)
    rel=np.sqrt(np.mean((y-src)**2,axis=1))/N
    s={"candidate":name,"disagreements":idx[bad].tolist(),
       "relative_rms":float(np.sqrt(np.mean(rel**2))),"maximum_relative_error":float(rel.max())}
    summary.append(s); print(s)
with open("/work/marginal_comparison.json","w") as f: json.dump(summary,f,indent=2)
