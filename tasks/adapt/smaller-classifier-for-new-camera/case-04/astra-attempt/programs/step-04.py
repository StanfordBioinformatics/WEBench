# WHY: Inspect conditioning and affine weight geometry, without evaluating any network input.
import numpy as np
S=np.load("/work/source_weights.npz")
B=np.load("/work/bias_algebra.npz")
for n in range(2,7):
    a=B[f"dc{n}"]
    sv=np.linalg.svd(a,compute_uv=False)
    print("DC",n,"singular value quantiles",np.round(np.quantile(sv,[0,.1,.25,.5,.75,1]),4))
m3,m4=B["cancel3"],B["cancel4"]
print("Residual-offset ordering violations",int((m4<m3).sum()),"of",len(m3))
print("Residual offset difference quantiles",np.round(np.quantile(m4-m3,[0,.1,.25,.5,.75,.9,1]),3))
f=S["fc1_w"]
r=f.sum(1)
print("fc1 row sum quantiles",np.round(np.quantile(r,[0,.1,.25,.5,.75,.9,1]),3))
print("fc1 row norm quantiles",np.round(np.quantile(np.linalg.norm(f,axis=1),[0,.1,.25,.5,.75,.9,1]),3))
print("fc1/output-weight correlation",
      np.round(np.corrcoef(np.vstack([r,S["fc2_w"]]))[0,1:],3))
for n in [5,6]:
    a=B[f"dc{n}"]
    sv=np.linalg.svd(a,compute_uv=False)
    print("DC energy",n,[(k,round(float((sv[:k]**2).sum()/(sv**2).sum()),3)) for k in [4,8,16,32,64]])
print("fc1 positive-sum count",int((r>0).sum()))
