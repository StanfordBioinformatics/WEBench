# WHY: Inspect only weights, domain bounds, and permitted calibration summary statistics.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
w=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
a=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
cal=np.asarray(W["calibration"])
np.savez("/work/source_arrays.npz", w=w,b=b,a=a,c=c,lo=lo,hi=hi)
mu=cal.mean(axis=0)
cov=np.cov(cal,rowvar=False,bias=True)
np.savez("/work/input_summary.npz",mu=mu,cov=cov)
mid=(lo+hi)/2
radius=(hi-lo)/2
center=w@mid+b
spread=np.abs(w)@radius
lower=center-spread; upper=center+spread
print("weight ranges",[(name,x.shape,float(x.min()),float(x.max()),float(np.linalg.norm(x))) for name,x in [("w",w),("b",b),("a",a),("c",c)]])
print("box",lo.min(),lo.max(),hi.min(),hi.max())
print("stable positive",np.flatnonzero(lower>=0))
print("stable negative",np.flatnonzero(upper<=0))
print("row norm W quantiles",np.quantile(np.linalg.norm(w,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("column norm A quantiles",np.quantile(np.linalg.norm(a,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("singular W",np.linalg.svd(w,compute_uv=False))
print("singular A",np.linalg.svd(a,compute_uv=False))
print("cov eigenvalues",np.linalg.eigvalsh(cov)[::-1])
