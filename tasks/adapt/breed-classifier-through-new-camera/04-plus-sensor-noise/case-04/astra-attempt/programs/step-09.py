# WHY: camera_operator_design — solve a weight-only regularized kernel projection, including reflection and padding, and write the candidate.
import numpy as np
from scipy.linalg import solve
D=np.load("/work/source_arrays.npz")
M=np.load("/work/metric_refined.npz")
P=np.load("/work/camera_moments.npz")
A=D["cam_gain"][0]*D["cam_mix"]
Cs=P["colors_by_scale"]; K=P["spatial_kernels"]; B=P["blur_matrix"]
gain=P["gain"]; J=np.diag(gain)
mu_x=M["mean"]; mu_y=P["mean_y"]
def patch_operators(offsets):
    E=np.zeros((32,len(offsets),64))
    for p,center in enumerate(range(0,64,2)):
        for k,offset in enumerate(offsets):
            if 0<=center+offset<64:
                E[p,k,center+offset]=1
    R=E@B
    xx=[]; xy=[]; yy=[]
    for T in K:
        xx.append(np.einsum("pik,kl,pjl->pij",E,T,E))
        xy.append(np.einsum("pik,kl,pjl->pij",E,T,R))
        yy.append(np.einsum("pik,kl,pjl->pij",R,T,R))
    return np.array(xx),np.array(xy),np.array(yy)
Xh,Yh,Zh=patch_operators([-1,0,1])
Xw,Yw,Zw=patch_operators([-2,-1,0,1,2])
Cxx=np.zeros((45,45))
Cxy=np.zeros((45,45))
Cyy_linear=np.zeros((45,45))
sensor_colors=np.array([A@C@A.T for C in Cs])
for s,C in enumerate(Cs):
    Cxx+=np.kron(C,np.kron(Xh[s].mean(0),Xw[s].mean(0)))
    Cxy+=np.kron(C@A.T@J,np.kron(Yh[s].mean(0),Yw[s].mean(0)))
    Cyy_linear+=np.kron(J@sensor_colors[s]@J,np.kron(Zh[s].mean(0),Zw[s].mean(0)))

# The square of a covariance kernel is positive semidefinite.
# Scale this quadratic-residual model to the camera equation's marginal residual variance.
dcurve=np.sqrt(P["curve_var"])/(16*P["var_u"])
Cyy_curve=np.zeros((45,45))
for s in range(len(Cs)):
    for t in range(len(Cs)):
        color=(sensor_colors[s]*sensor_colors[t])*np.outer(dcurve,dcurve)
        spatial=np.kron((Zh[s]*Zh[t]).mean(0),(Zw[s]*Zw[t]).mean(0))
        Cyy_curve+=np.kron(color,spatial)

mask=M["mask"]
mask_cov=M["mask_outer"]-np.outer(mask,mask)
Cxx+=np.kron(np.outer(mu_x,mu_x),mask_cov)
Cxy+=np.kron(np.outer(mu_x,mu_y),mask_cov)
Cyy_boundary=np.kron(np.outer(mu_y,mu_y),mask_cov)
Cyy_noise=np.kron(np.diag(P["noise_var"]),np.diag(mask))
Cyy=Cyy_linear+Cyy_curve+Cyy_noise+Cyy_boundary
Cyy=(Cyy+Cyy.T)/2
w=D["conv1_w"].reshape(32,45)
v=solve(Cyy,(w@Cxy).T,assume_a="pos").T
new_bias=D["conv1_b"]+w@np.kron(mu_x,mask)-v@np.kron(mu_y,mask)
names=[k for k in D.files if not k.startswith("cam_")]
answer={k:np.asarray(D[k],dtype=np.float64).copy() for k in names}
answer["conv1_w"]=v.reshape(32,3,3,5)
answer["conv1_b"]=new_bias.astype(np.float64)
np.savez("/work/answer.npz",**answer)

# Diagnostics are norms of weight operators in the stated analytic metric, not network activations.
target=np.einsum("oi,ij,oj->o",w,Cxx,w)
cross=np.einsum("oi,ij,oj->o",w,Cxy,v)
estimate=np.einsum("oi,ij,oj->o",v,Cyy,v)
residual=np.maximum(target-2*cross+estimate,0)
v0=np.einsum("oihw,ic->ochw",D["conv1_w"],np.linalg.inv(J@A)).reshape(32,45)
base_res=target-2*np.einsum("oi,ij,oj->o",w,Cxy,v0)+np.einsum("oi,ij,oj->o",v0,Cyy,v0)
print("Camera-metric eigenvalue range:",np.linalg.eigvalsh(Cyy)[[0,-1]])
print("Relative squared operator residual, affine-only:",base_res.sum()/target.sum())
print("Relative squared operator residual, projected:",residual.sum()/target.sum())
print("Projected residual by filter:",np.round(residual/target,3))
print("First-layer weight range:",v.min(),v.max())
print("First-layer bias range:",new_bias.min(),new_bias.max())
print("First-layer kernel norm ratios:",
      np.round(np.linalg.norm(v,axis=1)/np.linalg.norm(w,axis=1),2))
print("Saved arrays:",len(answer))
print("Later-layer arrays unchanged:",all(np.array_equal(answer[k],D[k]) for k in names if k not in ("conv1_w","conv1_b")))
np.savez("/work/operator_diagnostics.npz",Cxx=Cxx,Cxy=Cxy,Cyy=Cyy,
         Cyy_linear=Cyy_linear,Cyy_curve=Cyy_curve,Cyy_noise=Cyy_noise,
         Cyy_boundary=Cyy_boundary,target=target,residual=residual)
