# WHY: Inspect the supplied weight tensors and their spectra without evaluating a network.
import numpy as np, os
print("W type:",type(W))
print("files:",os.listdir("/work"))
for name in ("W1","b1","W2","b2","W3","b3"):
    x=np.asarray(W[name])
    print(name, x.shape, x.dtype, "range",x.min(),x.max(),"norm",np.linalg.norm(x),
          "mean",x.mean(),"std",x.std())
    if x.ndim==2:
        s=np.linalg.svd(x,compute_uv=False)
        print("singular values:",s[:30])
np.savez("/work/source_weights.npz",**{n:np.asarray(W[n],dtype=np.float64) for n in ("W1","b1","W2","b2","W3","b3")})
