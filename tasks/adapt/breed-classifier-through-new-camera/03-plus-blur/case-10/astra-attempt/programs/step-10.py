# WHY: Refine affine gamma compensation using a weight-derived mean and direct quadrature of the camera equation only.
import numpy as np
from scipy.special import roots_jacobi
d=np.load("/work/source_arrays.npz")
f=np.load("/work/final_design_diagnostics.npz")
m=np.load("/work/bias_mean_diagnostic.npz")
mu=m["theta"][:3]
Ac=d["cam_gain"][0]*d["cam_mix"]
C=f["colour_metric"]
blur_ratio=float(f["blur_ratio"])
a=Ac.sum(axis=1)
latent_mean=Ac@mu
latent_var=(4/3)*blur_ratio*np.einsum("ci,ij,cj->c",Ac,C,Ac)
fraction_mean=.5+latent_mean/(4*a)
fraction_var=latent_var/(16*a*a)
concentration=fraction_mean*(1-fraction_mean)/fraction_var-1
pa=fraction_mean*concentration
pb=(1-fraction_mean)*concentration
assert np.all(pa>0) and np.all(pb>0)
alpha=np.zeros(3); beta=np.zeros(3); error=np.zeros(3)
for c in range(3):
    nodes,weights=roots_jacobi(256,pb[c]-1,pa[c]-1)
    weights/=weights.sum()
    t=2*a[c]*nodes
    z=2*((1+t/2)**d["cam_gamma"][c]-1)
    et=weights@t; ez=weights@z
    alpha[c]=(weights@(t*z)-et*ez)/(weights@(z*z)-ez*ez)
    beta[c]=et-alpha[c]*ez
    error[c]=np.sqrt(weights@((alpha[c]*z+beta[c]-t)**2))
T=np.linalg.solve(Ac,np.diag(alpha))
offset=np.linalg.solve(Ac,beta)
H=f["H"].reshape(32,3,3,5)
answer=dict(np.load("/work/answer.npz"))
answer["conv1_w"]=np.einsum("ochw,cd->odhw",H,T)
vy=np.array([31/32,1,1])
vx=np.array([31/32,31/32,1,1,31/32])
answer["conv1_b"]=d["conv1_b"]+np.einsum("ochw,c,h,w->o",H,offset,vy,vx)
for name,value in answer.items():
    assert value.dtype==np.float64 and value.shape==d[name].shape
    assert np.isfinite(value).all() and np.max(np.abs(value))<=1e6
    if name not in ["conv1_w","conv1_b"]:
        assert np.array_equal(value,d[name])
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_gamma_diagnostics.npz",
         alpha=alpha,beta=beta,input_linear=T,input_offset=offset,
         mean_rgb=.5+.25*mu,latent_mean=latent_mean,latent_var=latent_var,
         beta_shape_a=pa,beta_shape_b=pb,camera_equation_rms_error=error)
print("Latent mean / variance:",latent_mean,latent_var)
print("Bounded distribution shape parameters:",pa,pb)
print("Final gamma inverse slopes / offsets:",alpha,beta)
print("Camera-equation RMS approximation errors:",error)
print("Final standardized RGB affine offset:",offset)
print("Final conv1 weight range:",answer["conv1_w"].min(),answer["conv1_w"].max())
print("Updated /work/answer.npz; all later-layer arrays remain identical.")
