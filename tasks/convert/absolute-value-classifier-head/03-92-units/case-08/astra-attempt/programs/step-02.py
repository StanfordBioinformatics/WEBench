# WHY: Analyze signed weight alignment and linear-form moments using only
# weights, exact box bounds, and permitted feature mean/covariance summaries.
import numpy as np
from scipy.spatial.distance import pdist, squareform
z=np.load("/work/source_arrays.npz")
S=z["src_W"]; b=z["src_b"]; A=z["src_A"]
X=z["calibration"]; mu=X.mean(axis=0); cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/moments.npz",mu=mu,cov=cov)
B=np.column_stack([S,b]); n=np.linalg.norm(B,axis=1); nw=np.linalg.norm(S,axis=1)
U=B/n[:,None]; Au=A*n
D=np.sqrt(np.maximum(0,2-2*np.abs(U@U.T)))
np.fill_diagonal(D,np.inf)
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
print("feature summary: mean norm",np.linalg.norm(mu),"covariance trace",np.trace(cov))
print("i ||W|| b/||W|| ||A||*||W|| mean/std nearest_signed_distance neighbor sign")
for i in range(128):
    j=np.argmin(D[i])
    print("%3d %8.4f %9.3f %9.4f %9.3f %9.5f %3d %+d"%
          (i,nw[i],b[i]/nw[i],np.linalg.norm(A[:,i])*nw[i],
           m[i]/max(sd[i],1e-15),D[i,j],j,np.sign(U[i]@U[j])))
pairs=sorted((D[i,j],i,j,np.sign(U[i]@U[j]),
              (A[:,i]@A[:,j])/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j])))
             for i in range(128) for j in range(i+1,128))
print("signed close pairs:")
for p in pairs:
    if p[0]<.08: print(p)
print("Moment mean range",m.min(),m.max(),"sd range",sd.min(),sd.max())
