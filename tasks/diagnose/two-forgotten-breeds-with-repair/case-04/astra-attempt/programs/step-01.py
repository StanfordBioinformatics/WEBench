# WHY: Inspect supplied weight statistics and singular spectra without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    if k=="names_ascii": continue
    print(k,a.shape,"range",np.min(a),np.max(a),"mean/std",np.mean(a),np.std(a),"norm",np.linalg.norm(a))
names=[''.join(chr(int(v)) for v in row if v) for row in W['names_ascii']]
print("Names:",list(enumerate(names)))
for k in ['conv5_w','conv6_w','fc1_w','fc2_w']:
    a=W[k].reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False)
    print(k,"spectrum",np.round(s[:20],4),"tail",np.round(s[-10:],4))
np.savez("/work/original.npz",**{k:np.array(v) for k,v in W.items()})
