# WHY: Analyze weight alignment and pre-activation moments using only data mean/covariance.
import numpy as np
S=np.load("/work/source_arrays.npz")
M,b,A=S["src_W"],S["src_b"],S["src_A"]
X=S["calibration"]
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/moments.npz",mu=mu,cov=cov)
R=np.c_[M,b]
rn=np.linalg.norm(R,axis=1); wn=np.linalg.norm(M,axis=1)
G=R@R.T/np.outer(rn,rn); np.fill_diagonal(G,0)
Gw=M@M.T/np.outer(wn,wn); np.fill_diagonal(Gw,0)
means=M@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",M,cov,M),0))
print("i  ||W||  bias  ||A||  mean  sd  mean/sd  aug-neighbor/cos  W-neighbor/cos")
for i in range(128):
    j=np.argmax(abs(G[i])); k=np.argmax(abs(Gw[i]))
    print(f"{i:3d} {wn[i]:6.3f} {b[i]:7.3f} {np.linalg.norm(A[:,i]):6.3f} "
          f"{means[i]:7.3f} {sd[i]:6.3f} {means[i]/sd[i]:7.2f} "
          f"{j:3d}/{G[i,j]: .7f} {k:3d}/{Gw[i,k]: .7f}")
print("calibration coordinate mean range",mu.min(),mu.max())
print("covariance eigenvalues",np.linalg.eigvalsh(cov)[::-1])
