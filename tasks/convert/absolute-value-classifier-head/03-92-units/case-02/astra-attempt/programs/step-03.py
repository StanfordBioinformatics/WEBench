# WHY: Compute affine-form moment margins from permitted summary statistics, plus weight-only cancellation residuals.
import numpy as np
z=np.load('/work/source_arrays.npz'); p=np.load('/work/moments.npz')
M,b,A=[z[k] for k in ['src_W','src_b','src_A']]
mu,cov=p['mean'],p['cov']
mean=M@mu+b
std=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',M,cov,M),0))
T=np.column_stack([M,b]); s=np.linalg.norm(T,axis=1)
U=T/s[:,None]; B=A*s
g=U@U.T
norm=np.linalg.norm(B,axis=0)
print("Moment margins (not per-example activations), sorted:")
for i in np.argsort(mean/std):
    print(f"{i:3d} mean={mean[i]: 9.5f} sd={std[i]:8.5f} margin={mean[i]/std[i]: 8.3f} output_norm={np.linalg.norm(A[:,i]):8.5f}")
print("Cancellation pairs, normalized coefficient sums and row mismatch:")
for i in range(128):
    for j in range(i+1,128):
        if g[i,j]>.998 and np.dot(B[:,i],B[:,j])<0:
            print(i,j,"sum norm",np.linalg.norm(B[:,i]+B[:,j]),"diff row norm",np.linalg.norm(U[i]-U[j]),
                  "mean diff", (U[i,:128]-U[j,:128])@mu+U[i,-1]-U[j,-1],
                  "sd diff",np.sqrt((U[i,:128]-U[j,:128])@cov@(U[i,:128]-U[j,:128])))
print("Calibration covariance eigenvalues:",np.linalg.eigvalsh(cov)[[0,10,30,60,90,110,120,127]])
