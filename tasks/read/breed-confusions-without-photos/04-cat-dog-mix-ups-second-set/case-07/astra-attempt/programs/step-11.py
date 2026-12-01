# WHY: Fit a positive-semidefinite patch metric to weight/bias equations and contract weight-derived class directions with it; no image is evaluated.
import numpy as np
from scipy.optimize import nnls,brentq
from scipy.special import ndtr
w=np.load("/work/weights_copy.npz")
sc=np.load("/work/bias_scales.npz")
K=w["conv1_w"].reshape(32,45)
D=w["conv1_w"].sum((2,3))
rgb=np.linalg.lstsq(D,-w["conv1_b"],rcond=None)[0]
beta=w["conv1_b"]+D@rgb
mu=sc["before2"]
phi=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
sig=np.array([brentq(lambda s:s*phi(b/s)+b*ndtr(b/s)-m,1e-5,10) for b,m in zip(beta,mu)])
gate=ndtr(beta/sig)
yx=np.array([(y,x) for y in range(3) for x in range(5)])
dist=((yx[:,None]-yx[None,:])**2).sum(2)
colors=[np.array(v,dtype=float) for v in [(1,1,1),(1,-1,0),(1,1,-2),(1,0,0),(0,1,0),(0,0,1)]]
colors=[v/np.linalg.norm(v) for v in colors]
basis=[];names=[]
for ci,c in enumerate(colors):
    for ell in [0,.5,1,2,4,100]:
        T=np.eye(15) if ell==0 else np.exp(-dist/(2*ell*ell))
        basis.append(np.kron(np.outer(c,c),T))
        names.append((ci,ell))
F=np.column_stack([np.einsum("ij,jk,ik->i",K,Q,K) for Q in basis])
coef=nnls(np.vstack([F,.02*np.eye(len(basis))]),np.r_[sig*sig,np.zeros(len(basis))],maxiter=10000)[0]
Cov=sum(c*Q for c,Q in zip(coef,basis))
print("RGB equation estimate",rgb)
print("bias residual",np.round(beta,3))
print("metric variance relative error",np.linalg.norm(F@coef-sig*sig)/np.linalg.norm(sig*sig))
print("nonzero basis",[(names[i],round(float(c),4)) for i,c in enumerate(coef) if c>.001])
print("RGB marginal covariance\n",np.round(Cov[np.ix_([7,22,37],[7,22,37])],3))
# Linear and quadratic filter signatures under the weight-derived metric.
V=K@Cov
mean_rgb=(gate[:,None]*V).reshape(32,3,3,5).mean((2,3))
Z=V.reshape(32,3,3,5)
quadscale=phi(beta/sig)/sig
q_luma=((Z.sum(1))**2).mean((1,2))*quadscale
q_dx=(np.diff(Z.sum(1),axis=2)**2).mean((1,2))*quadscale
q_dy=(np.diff(Z.sum(1),axis=1)**2).mean((1,2))*quadscale
q_color=(Z.mean((2,3))**2)*quadscale[:,None]
desc=np.column_stack([mean_rgb,q_luma,q_dx,q_dy,q_color])
np.set_printoptions(precision=3,suppress=True,linewidth=200)
print("descriptors: mean RGB, luma-square, dx-square, dy-square, RGB-square")
for filename,keys in [
 ("/work/filter_associations.npz",["linear","deconv"]),
 ("/work/normalized_associations.npz",["whiten025","whiten05","deconv_center","linear_biasgate"]),
 ("/work/inverse_associations.npz",["degree","degree_pos","contrast_pos"])]:
    a=np.load(filename)
    for key in keys:
        B=a[key]
        print("\n",key,"\n",B@desc)
        print("pair contrasts\n",np.array([(B[i]-B[j])@desc for i,j in [(0,4),(1,3),(2,6),(5,7)]]))
np.savez("/work/patch_metric.npz",Cov=Cov,descriptors=desc,gate=gate,beta=beta,sigma=sig,rgb=rgb)
