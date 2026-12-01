# WHY: Inspect weight structure and domain bounds; calibration is used only for mean and covariance.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("Keys:", list(W.keys()))
S=np.asarray(W['src_W']); b=np.asarray(W['src_b']); A=np.asarray(W['src_A']); c=np.asarray(W['src_c'])
lo=np.asarray(W['box_lo']); hi=np.asarray(W['box_hi']); X=np.asarray(W['calibration'])
mu=X.mean(0); cov=np.cov(X,rowvar=False,bias=True)
B=np.column_stack([S,b])
norm=np.linalg.norm(B,axis=1)
U=B/norm[:,None]; O=A*norm[None,:]
corr=U@U.T
dist=np.sqrt(np.maximum(0,2-2*np.abs(corr))); np.fill_diagonal(dist,np.inf)
low=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
high=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',S,cov,S)))
print("Shapes",S.shape,A.shape)
print("Weight norms quantiles:",np.quantile(norm,[0,.1,.5,.9,1]))
print("Effective output norms quantiles:",np.quantile(np.linalg.norm(O,axis=0),[0,.1,.5,.9,1]))
print("Box-positive:",np.where(low>=0)[0], "Box-negative:",np.where(high<=0)[0])
print("Nearest projective affine-row distances quantiles:",np.quantile(dist.min(1),[0,.1,.25,.5,.75,.9,1]))
print("A singular values:",np.linalg.svd(A,compute_uv=False))
print("A W singular values:",np.linalg.svd(A@S,compute_uv=False))
print("Calibration covariance eigenvalues:",np.linalg.eigvalsh(cov)[::-1][:25])
print("unit, row norm, effective output norm, mean/sd, nearest unit, distance, orientation")
for i in range(128):
    j=int(np.argmin(dist[i]))
    print(i,*(f"{v:.6g}" for v in [norm[i],np.linalg.norm(O[:,i]),m[i]/max(sd[i],1e-30)]),
          j, f"{dist[i,j]:.6g}",int(np.sign(corr[i,j])))
np.savez('/work/inspection.npz',S=S,b=b,A=A,c=c,lo=lo,hi=hi,mu=mu,cov=cov,
         B=B,U=U,O=O,norm=norm,low=low,high=high,m=m,sd=sd,dist=dist,corr=corr)
np.save('/work/calibration.npy',X)
