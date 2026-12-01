# WHY: Compute permitted mean/covariance projections and weight-only pair diagnostics, without evaluating a network on any vector.
import numpy as np
z=np.load("/work/source_copy.npz")
S,b,A=[z[k] for k in ["src_W","src_b","src_A"]]
X=z["calibration"]
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
m=S@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
R=np.c_[S,b]
T=R/np.linalg.norm(R,axis=1,keepdims=True)
pairs=[(i,j) for i in range(128) for j in range(i+1,128) if abs(T[i]@T[j])>.999]
paired=set(sum(([i,j] for i,j in pairs),[]))
print("Unpaired: index, bias, mean projection, projected sd, ratio, output norm")
for i in sorted(set(range(128))-paired):
    print(i, *[round(v,6) for v in (b[i],m[i],sd[i],m[i]/sd[i],np.linalg.norm(A[:,i]))])
print("Pair centered residual sizes")
for i,j in pairs:
    orient=np.sign(R[i]@R[j])
    r1=R[i]/np.linalg.norm(R[i])
    r2=orient*R[j]/np.linalg.norm(R[j])
    delta=r2-r1
    err=np.sqrt(delta[:-1]@cov@delta[:-1]+(delta[:-1]@mu+delta[-1])**2)
    print(i,j,"orient",orient,"summary residual",err,
          "output weighted size",min(np.linalg.norm(A[:,i])*np.linalg.norm(R[i]),
                                     np.linalg.norm(A[:,j])*np.linalg.norm(R[j]))*err)
np.savez("/work/summaries.npz",mu=mu,cov=cov,m=m,sd=sd,pairs=np.array(pairs))
