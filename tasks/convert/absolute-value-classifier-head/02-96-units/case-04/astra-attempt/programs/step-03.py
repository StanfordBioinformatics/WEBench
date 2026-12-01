# WHY: Use only calibration mean/covariance and weight tensors to assess sign margins.
import numpy as np
s=np.load('/work/source_arrays.npz')
w,b,a=[s[k] for k in ('src_W','src_b','src_A')]
x=s['calibration']
mu=x.mean(axis=0)
xc=x-mu
cov=xc.T@xc/len(x)
m=w@mu+b
sd=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',w,cov,w),0))
margin=m/np.maximum(sd,1e-300)
outnorm=np.linalg.norm(a,axis=0)
print("Covariance trace",np.trace(cov),"mean norm",np.linalg.norm(mu))
print("Units sorted by absolute moment margin:")
for i in np.argsort(-np.abs(margin)):
    print(f"{i:3d} margin {margin[i]:9.4f} mean {m[i]:9.4f} sd {sd[i]:8.4f} "
          f"Anorm {outnorm[i]:8.4f} bias {b[i]:9.4f}")
np.savez('/work/moments.npz',mu=mu,cov=cov,m=m,sd=sd,margin=margin)
