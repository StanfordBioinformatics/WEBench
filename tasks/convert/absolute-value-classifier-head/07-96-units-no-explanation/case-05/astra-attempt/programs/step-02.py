# WHY: Find redundant affine weight directions and inspect their summary-statistic scales; no network is run.
import numpy as np
z=np.load("/work/source_arrays.npz")
w,b,a=z["w"],z["b"],z["a"]
s=np.load("/work/input_summary.npz"); mu,cov=s["mu"],s["cov"]
p=np.column_stack([w,b])
pn=np.linalg.norm(p,axis=1)
cos=(p@p.T)/np.outer(pn,pn)
np.fill_diagonal(cos,0)
nearest=np.argmax(np.abs(cos),axis=1)
m=w@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",w,cov,w),0))
print("i normW b normA projected_mean projected_sd mean/sd nearest cosine")
for i in range(128):
    j=nearest[i]
    print(f"{i:3d} {np.linalg.norm(w[i]):7.4f} {b[i]:8.4f} {np.linalg.norm(a[:,i]):7.4f} {m[i]:8.4f} {sd[i]:7.4f} {m[i]/sd[i]:7.3f} {j:3d} {cos[i,j]: .9f}")
print("pairs cosine magnitude > .999")
for i in range(128):
    for j in range(i):
        if abs(cos[i,j])>.999:
            scale=p[i]@p[j]/(p[j]@p[j])
            print(i,j,"cos",cos[i,j],"scale",scale,"residual",np.linalg.norm(p[i]-scale*p[j]))
print("augmented singular values tail",np.linalg.svd(p,compute_uv=False)[75:])
