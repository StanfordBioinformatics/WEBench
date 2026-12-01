# WHY: Audit the candidate using weight-only diagnostics and algebraic reconstruction errors.
import numpy as np
import sys
sys.path.insert(0,"/work")
import tensor_compress as base
import tensor_offsets as free
Q=np.load("/work/free_best.npz")
U,out,offsets=Q["U"],Q["out"],Q["offsets"]
mix=U@base.Xi
ans=np.load("/work/answer.npz")
for name in ans.files:
    a=ans[name]
    print(name,a.shape,a.dtype,"norm",np.linalg.norm(a),"range",a.min(),a.max())
print("mix row norm",np.quantile(np.linalg.norm(mix,axis=1),[0,.25,.5,.75,1]))
print("mix row sum",np.quantile(mix.sum(1),[0,.25,.5,.75,1]))
print("mix positive / negative sums",mix.clip(0,None).sum(),mix.clip(None,0).sum())
print("nearest source geometric cosine",np.quantile((base.X@U.T).max(0),[0,.25,.5,.75,1]))
print("new physical filter norm",np.quantile(np.linalg.norm(ans["conv6_w"].reshape(28,-1),axis=1),[0,.25,.5,.75,1]))
print("fc1 bias change",np.quantile(ans["fc1_b"]-base.ab,[0,.25,.5,.75,1]))
from scipy.special import ndtr
linear_source=(base.A*ndtr(base.t)[None,:])@base.F
linear_new=(out*ndtr(offsets)[None,:])@ans["conv6_w"].reshape(28,-1)
print("unweighted linear tensor relative squared error",np.sum((linear_source-linear_new)**2)/np.sum(linear_source**2))
print("best local tensor residual",float(Q["loss"])/free.constant)
# Source and candidate symbolic mean cancellation under the chosen BN-based design.
mu=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
print("symbolic constant-tensor discrepancy",
      np.linalg.norm(base.ab+base.C@mu(base.t)-ans["fc1_b"]-out@mu(offsets)))
print("All entries finite/bounded",
      all(np.isfinite(ans[n]).all() and np.max(np.abs(ans[n]))<=1e6 for n in ans.files))
