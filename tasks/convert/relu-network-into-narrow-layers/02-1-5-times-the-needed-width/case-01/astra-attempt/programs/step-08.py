# WHY: Analyze only saved EXECUTE outputs and submitted tensors, without running a network.
import numpy as np
max_abs=0.0
max_scaled=0.0
count=0
for n in (1,2):
    p=np.load(f"/work/pass_{n}.npz")
    source=p["source__outputs"]
    target=p["answer__outputs"]
    error=np.abs(target-source)
    scaled=error/np.maximum(1.0,np.abs(source))
    count+=source.shape[0]
    max_abs=max(max_abs,float(error.max()))
    max_scaled=max(max_scaled,float(scaled.max()))
    print(f"Pass {n}: maximum absolute error {error.max():.12g}; "
          f"maximum tolerance-scaled error {scaled.max():.12g}")
a=np.load("/work/answer.npz")
expected={"A1":(5,3),"b1":(5,),"A2":(12,5),"b2":(12,),
          "A3":(22,12),"b3":(22,),"A4":(11,11),"b4":(11,),
          "A5":(11,11),"b5":(11,),"V":(2,11),"c":(2,)}
assert set(a.files)==set(expected)
for k,shape in expected.items():
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e15
b=np.load("/work/design_bounds.npz")
print("Total tested inputs:",count)
print("Overall maximum absolute error:",max_abs)
print("Overall maximum tolerance-scaled error:",max_scaled)
print("Analytic approximation bound, excluding floating-point rounding:",
      b["snake_error"]+b["softsign_error"])
print("All saved tensor constraints verified.")
