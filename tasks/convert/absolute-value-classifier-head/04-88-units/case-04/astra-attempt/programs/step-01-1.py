# WHY: Inspect only supplied weights and input summary statistics; no network is evaluated.
import numpy as np, os
print(type(W), list(W.keys()))
os.makedirs('/work', exist_ok=True)
np.savez('/work/source_arrays.npz', **{k: np.asarray(W[k]) for k in W})
S=np.asarray(W['src_W']); b=np.asarray(W['src_b']); A=np.asarray(W['src_A'])
lo=np.asarray(W['box_lo']); hi=np.asarray(W['box_hi'])
P=np.column_stack([S,b])
r=np.linalg.norm(P,axis=1); a=np.linalg.norm(A,axis=0)
D=(P/r[:,None])@(P/r[:,None]).T
np.fill_diagonal(D,0)
print("input norms",np.round(r,4))
print("output times input norms",np.round(a*r,4))
print("closest abs-cosine quantiles",np.quantile(np.max(np.abs(D),axis=1),[0,.1,.25,.5,.75,.9,1]))
print("linear singular values",np.linalg.svd(A@S,compute_uv=False))
low=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
high=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box stable positive",np.where(low>=0)[0],"negative",np.where(high<=0)[0])
print("box range",lo.min(),lo.max(),hi.min(),hi.max())
print("calibration covariance eigenspectrum", np.linalg.eigvalsh(np.cov(W['calibration'],rowvar=False))[[0,31,63,95,111,119,123,127]])
for i in range(128):
 j=np.argmax(np.abs(D[i]))
 print(i, j, round(D[i,j],7), round(r[i],5), round(a[i]*r[i],5), round(low[i],3), round(high[i],3))
