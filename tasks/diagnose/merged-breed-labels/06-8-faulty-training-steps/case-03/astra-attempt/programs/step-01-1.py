# WHY: Inspect head weight statistics without evaluating the network on inputs.
import numpy as np
from pathlib import Path
print("Weight arrays:", [(k, v.shape) for k,v in W.items()])
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
F=np.asarray(W["fc1_w"])
np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("fc2 per row: mean, median, std, norm, positive fraction, bias")
print(np.column_stack([A.mean(1),np.median(A,axis=1),A.std(1),np.linalg.norm(A,axis=1),(A>0).mean(1),b]))
print("fc2 column sum quantiles:",np.quantile(A.sum(0),[0,.05,.25,.5,.75,.95,1]))
print("fc1 row mean/std/norm and bias quantiles")
print(np.quantile(np.column_stack([F.mean(1),F.std(1),np.linalg.norm(F,axis=1),W["fc1_b"]]),[0,.1,.25,.5,.75,.9,1],axis=0))
print("fc2 cosine similarities")
print(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
