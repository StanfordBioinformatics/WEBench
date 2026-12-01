# WHY: Analyze weight alignments and input moments to identify redundant and likely sign-fixed units.
import numpy as np
w,b,a,c,lo,hi,x=[np.asarray(W[k]) for k in
    ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]]
mu=x.mean(axis=0)
cov=np.cov(x,rowvar=False,bias=True)
np.savez("/work/moments.npz",mu=mu,cov=cov)
r=np.linalg.norm(w,axis=1)
g=(w/r[:,None])@(w/r[:,None]).T
np.fill_diagonal(g,0)
mn=w@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",w,cov,w),0))
best=np.argmax(abs(g),axis=1)
print("i  Wnorm Anorm bias mean/std best cosine normalized_bias_difference")
for i in range(128):
    j=best[i]; s=np.sign(g[i,j])
    print(f"{i:3d} {r[i]:7.4f} {np.linalg.norm(a[:,i]):7.4f} {b[i]:8.4f} "
          f"{mn[i]/sd[i]:8.3f} {j:3d} {g[i,j]:10.7f} {b[i]/r[i]-s*b[j]/r[j]:9.5f}")
print("moment covariance eigenvalues",np.linalg.eigvalsh(cov)[::-1])
print("near W pairs with output alignment")
for i,j in np.argwhere(np.triu(abs(g),1)>.99):
    ai=a[:,i]*r[i]; aj=a[:,j]*r[j]
    print(int(i),int(j),"cosW",g[i,j],"b diff",b[i]/r[i]-np.sign(g[i,j])*b[j]/r[j],
          "cosA",ai@aj/np.linalg.norm(ai)/np.linalg.norm(aj),
          "norms",np.linalg.norm(ai),np.linalg.norm(aj))
