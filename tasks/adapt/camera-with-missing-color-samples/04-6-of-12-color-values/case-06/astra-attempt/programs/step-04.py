# WHY: Derive a covariance-based camera inverse and quantify its weight-space reconstruction error.
import numpy as np
S=dict(np.load("/work/source_arrays.npz"))
E=dict(np.load("/work/moment_equations.npz"))
A,b,H,mu=(E[k] for k in ("A","b","H","mu"))
pairs=[(c,d) for c in range(3) for d in range(c,3)]
scale=b+0.01
coef=np.linalg.lstsq(A/scale[:,None],b/scale,rcond=None)[0]
B=np.zeros((4,3,3))
for m in range(4):
    for j,(c,d) in enumerate(pairs):
        B[m,c,d]=B[m,d,c]=coef[6*m+j]
Sigma=np.einsum("mcd,ms,mt->csdt",B,H,H).reshape(12,12)
M=np.zeros((12,12))
for a in range(2):
    for bb in range(2):
        s=2*a+bb
        for k in range(3):
            for c in range(3):
                M[k*4+s,c*4+s]=S["cam_resp"][a,bb,k,c]
active=np.where(np.linalg.norm(M,axis=1)>0)[0]
Ma=M[active]
Ractive=np.linalg.solve(Ma@Sigma@Ma.T,Ma@Sigma).T
R=np.zeros((12,12))
R[:,active]=Ractive
P=R@M
post=Sigma-P@Sigma
post=(post+post.T)/2
V=S["conv1_w"].reshape(96,12)
vtotal=np.einsum("oi,ij,oj->o",V,Sigma,V)
vmissing=np.einsum("oi,ij,oj->o",V,post,V)
fraction=vmissing/vtotal
np.set_printoptions(precision=6,suppress=True)
print("camera covariance condition",np.linalg.cond(Ma@Sigma@Ma.T))
print("reconstruction weight max",abs(R).max())
print("data-consistency residual",abs(M@R@M-M).max())
print("posterior covariance eigenvalues",np.linalg.eigvalsh(post))
print("input variance lost",np.trace(post)/np.trace(Sigma))
print("per-color pixel reconstruction RMS (pixel units)",
      np.sqrt(np.diag(post).reshape(3,4).mean(axis=1))/4)
print("first-layer variance-loss quantiles",np.quantile(fraction,[0,.1,.25,.5,.75,.9,.95,1]))
idx=np.argsort(fraction)[-12:]
print("most affected filters: index, variance, lost fraction")
print(np.stack([idx,b[idx],fraction[idx]],axis=1))
print("BN-normalized total variance lost",
      np.sum(S["bn1_g"]**2*vmissing/(b+1e-5))/
      np.sum(S["bn1_g"]**2*vtotal/(b+1e-5)))
np.savez("/work/camera_inverse.npz",Sigma=Sigma,M=M,R=R,mu=np.repeat(mu,4),
         post=post,vtotal=vtotal,vmissing=vmissing,fraction=fraction,H=H,B=B)
