# WHY: Analyze row relationships and weight projections of permitted data summary statistics, not individual activations.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]; X=W["calibration"]
mu=X.mean(axis=0)
Y=X-mu
cov=Y.T@Y/(len(X)-1)
np.savez("/work/moments.npz",mu=mu,cov=cov)
T=np.column_stack((S,b)); norm=np.linalg.norm(T,axis=1); U=T/norm[:,None]
sim=U@U.T
outnorm=np.linalg.norm(A,axis=0)
m=S@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
B=A*norm[None,:]
print("negative row pairs < -.90:")
print(sorted((float(sim[i,j]),i,j) for i in range(128) for j in range(i) if sim[i,j]<-.90))
print("index  |W,b|  |A|   invariant-strength  bias  mean/sd  mean   sd   nearest(index,cos)")
for i in range(128):
    others=np.abs(sim[i]).copy(); others[i]=0; j=others.argmax()
    print(f"{i:3d} {norm[i]:7.3f} {outnorm[i]:7.4f} {norm[i]*outnorm[i]:8.4f} {b[i]:8.3f} {m[i]/sd[i]:8.3f} {m[i]:8.3f} {sd[i]:8.3f} ({j:3d},{sim[i,j]: .7f})")
print("output rank singular values:",np.linalg.svd(A,compute_uv=False))
