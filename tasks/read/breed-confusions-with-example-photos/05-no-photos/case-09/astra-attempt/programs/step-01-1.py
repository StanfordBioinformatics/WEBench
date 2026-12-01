# WHY: Inspect the supplied weights and head geometry without evaluating the network on any input.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k,a.shape,"range",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
np.savez('/work/weights_copy.npz', **{k:np.asarray(v) for k,v in W.items()})
F=np.asarray(W['fc2_w'])
print("fc2 biases",W['fc2_b'])
print("fc2 norms",np.linalg.norm(F,axis=1))
print("fc2 cosine\n",np.round((F@F.T)/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]),3))
print("fc1 bias",np.quantile(W['fc1_b'],[0,.1,.25,.5,.75,.9,1]))
