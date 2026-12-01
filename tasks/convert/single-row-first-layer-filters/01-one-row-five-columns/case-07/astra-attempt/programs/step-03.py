# WHY: Examine folded-bias/weight alignment and kernel norms under fixed smoothness metrics, using supplied weights only.
import numpy as np
from scipy.optimize import lsq_linear
w=np.asarray(W["conv1_w"])
b=np.asarray(W["conv1_b"])
dc=w.sum(axis=(2,3))
A=np.column_stack((np.ones(32),-dc))
sol=np.linalg.lstsq(A,b,rcond=None)[0]
print("Bias alignment: shared intercept, three colour offsets:",sol)
print("Residual RMS:",np.sqrt(np.mean((A@sol-b)**2)))
print("Residuals:",np.round(b-A@sol,3))

w2=np.asarray(W["conv2_w"])
vy=np.array([15/16,15/16,1.,1.,15/16])
vx=np.array([15/16,1.,1.])
S=np.einsum("oiyx,y,x->oi",w2,vy,vx)
print("conv2 spatial-sum singular values:",np.round(np.linalg.svd(S,compute_uv=False),3))
m=np.linalg.lstsq(S,-np.asarray(W["conv2_b"]),rcond=None)[0]
print("Unconstrained folded-offset solution:",np.round(m,3))
print("Folded-offset residual RMS:",np.sqrt(np.mean((S@m+W["conv2_b"])**2)))
mr=lsq_linear(np.vstack([S,np.eye(32)]),
              np.r_[-np.asarray(W["conv2_b"]),np.full(32,0.35)],
              bounds=(0.,1.5)).x
print("Regularized positive folded-offset solution:",np.round(mr,3))
print("Regularized folded-offset residual RMS:",np.sqrt(np.mean((S@mr+W["conv2_b"])**2)))

coords=np.array([(y,x) for y in range(3) for x in range(5)])
d2=np.sum((coords[:,None]-coords[None,:])**2,axis=2)
a=w.reshape(32,45)
color=.95*np.ones((3,3))+.05*np.eye(3)
print("Fixed Gaussian spatial-metric kernel norms, length scales .7, 1, 1.5, 2, 3:")
qs=[]
for sig in [.7,1.,1.5,2.,3.]:
    C=np.kron(color,np.exp(-d2/(2*sig**2)))
    qs.append(np.sqrt(np.einsum("oi,ij,oj->o",a,C,a)))
print(np.round(np.array(qs).T,3))
np.savez("/work/weight_analysis.npz", bias_alignment=sol, offset_proxy=mr, S2=S)
