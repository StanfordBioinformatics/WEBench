# WHY: Correct and recheck the analytic gradient of the weights-only objective.
from pathlib import Path
p=Path("/work/tensor_compression.py")
s=p.read_text().replace("+4*(R*HC)@B","+2*(R*HC)@B")
p.write_text(s)
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
W=dict(np.load("/work/source_weights.npz"))
K=np.load("/work/compression_setup.npz")["K"]
obj=TensorCompression(W,K,dim=40)
x=obj.init(seed=0); f,g=obj.fun(x)
rng=np.random.default_rng(2026)
print("tensor loss",f)
for mode in ["all","directions","shifts"]:
    for _ in range(2):
        d=rng.normal(size=x.size)
        if mode=="directions": d[800:]=0
        if mode=="shifts": d[:800]=0
        d/=np.linalg.norm(d)
        eps=1e-5
        fd=(obj.fun(x+eps*d)[0]-obj.fun(x-eps*d)[0])/(2*eps)
        print(mode,"finite difference",fd,"analytic",g@d,"error",fd-g@d)
