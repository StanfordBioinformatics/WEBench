# WHY: Analyze saved comparisons of pre-existing candidates, without constructing or fitting weights.
import numpy as np, json
N=2.4444730404703066
idx=np.load("/work/marginal_indices.npy")
src=np.load("/work/validation_272_outputs.npz")["source"][idx]
for name,passes in [("tensor_opt_r10",[43,44]),("tensor_opt_r9",[45,46])]:
    y=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in passes])
    bad=src.argmax(axis=1)!=y.argmax(axis=1)
    rel=np.sqrt(np.mean((y-src)**2,axis=1))/N
    print({"candidate":name,"disagreements":idx[bad].tolist(),
           "relative_rms":float(np.sqrt(np.mean(rel**2))),
           "maximum_relative_error":float(rel.max())})
