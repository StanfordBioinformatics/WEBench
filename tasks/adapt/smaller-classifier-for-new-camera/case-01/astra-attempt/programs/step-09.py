# WHY: Assemble the prescribed SensorNet entirely from weight transformations, kernel resampling, and fixed analytic approximations.
import numpy as np, sys
sys.path.insert(0,"/work")
from weight_design import *
s=np.load("/work/source_weights.npz"); m=np.load("/work/centering.npz")
p=np.load("/work/camera_projection.npz"); t=np.load("/work/tail_design.npz")
rt=np.sqrt(np.pi-1)
mu={l:m[f"m{l}"] for l in range(6)}
beta={l:s[f"conv{l}_b"]+boundary_dc(full_weight(s,l),{1:64,2:32,3:16,4:8,5:8,6:8}[l],2 if l==3 else 1)@mu[l-1] for l in range(1,7)}
# Source-derived kernel metrics, used only for tensor normalization and geometric merging.
cov1=correlation_metric(p["original_gram"],rt*mu[1])
Z2o=embedding(s["conv2_w"],cov1,1.1)
cov2=correlation_metric(Z2o@Z2o.T,rt*mu[2])
Z3o=embedding(s["conv3_w"],cov2,.85)
cov3=correlation_metric(Z3o@Z3o.T,.9*mu[3])
w4=full_weight(s,4); w4[:,:,1,1]+=np.eye(96)
Z4o=embedding(w4,cov3,1.3)
cov4=correlation_metric(Z4o@Z4o.T,mu[4])
Z5o=embedding(s["conv5_w"],cov4,1.5)
cov5=correlation_metric(Z5o@Z5o.T,rt*mu[5])
Z6o=embedding(s["conv6_w"],cov5,1.5)
mu6=np.full(128,float(np.mean(mu[5])))
norm6o=np.linalg.norm(Z6o,axis=1)
out={}; maps={}

# First convolution: camera-domain optical projection, then positive channel merging.
w=p["filters"]; Z=w.reshape(32,-1)@psqrt(p["metric"])
B,T,R,norms,BZ=merge_rows(w,Z,16,t["imp1"])
b=T@beta[1]-boundary_dc(B,64)@p["camera_mean"]
base=merged_center(T,norms,np.sqrt(np.diag(p["original_gram"])),mu[1],beta[1])
nu1=1.55*base
cov1n=correlation_metric(BZ@BZ.T,1.05*rt*base)
out["c1_w"]=B; out["c1_b"]=b
maps.update(T1=T,R1=R,nu1=nu1,base1=base)
print("c1 center range",nu1.min(),nu1.max())

# Second convolution: 5x3 -> 3x3 mass-preserving kernel resampling.
w=np.einsum("oihw,ij->ojhw",s["conv2_w"],R)
w=resize_kernel(w,3,3)
Z=embedding(w,cov1n,1.1)
B,T,R,norms,BZ=merge_rows(w,Z,32,t["imp2"])
b=T@beta[2]-boundary_dc(B,32)@nu1
base=merged_center(T,norms,np.linalg.norm(Z2o,axis=1),mu[2],beta[2])
nu2=1.50*base
cov2n=correlation_metric(BZ@BZ.T,1.05*rt*base)
out["c2_w"]=B; out["c2_b"]=b
maps.update(T2=T,R2=R,nu2=nu2,base2=base)
print("c2 center range",nu2.min(),nu2.max())

# Third convolution: contract source dilation into the required 3x3 support.
w=np.einsum("oihw,ij->ojhw",s["conv3_w"],R)
Z=embedding(w,cov2n,1.35)
B,T,R,norms,BZ=merge_rows(w,Z,64,t["imp3"])
b=T@beta[3]-boundary_dc(B,16)@nu2
nu3=.95*merged_center(T,norms,np.linalg.norm(Z3o,axis=1),mu[3],beta[3],pooled=True)
cov3n=correlation_metric(BZ@BZ.T,.9*nu3)
out["c3_w"]=B; out["c3_b"]=b
maps.update(T3=T,R3=R,nu3=nu3)
print("c3 center range",nu3.min(),nu3.max())

# Fourth convolution: contracted residual/conv5/conv6 weight product.
w=np.einsum("oihw,ij->ojhw",t["tail"],R)
w=resize_kernel(w,3,3)
edge=np.outer([7/8,1,7/8],[7/8,1,7/8])
w=w/edge[None,None]
Z=embedding(w,cov3n,1.3)
B,T,R,norms,BZ=merge_rows(w,Z,64,t["imp6"])
b=T@beta[6]-boundary_dc(B,8)@nu3
nu4=merged_center(T,norms,norm6o,mu6,beta[6])
out["c4_w"]=B; out["c4_b"]=b
maps.update(T4=T,R4=R,nu4=nu4)
print("c4 center range",nu4.min(),nu4.max())

# First-order attention correction: a supplied weight vector multiplied by a weight Gram metric.
cov6=correlation_metric(Z6o@Z6o.T,rt*mu6)
attn_shift=cov6@s["attn_q"]
head=t["head"]
out["fc_w"]=head@R
out["fc_b"]=t["head_b"]+head@(mu6+attn_shift)-out["fc_w"]@nu4
maps.update(mu6=mu6,attn_shift=attn_shift)
for k,v in out.items():
    out[k]=np.asarray(v,dtype=np.float64)
    assert np.isfinite(v).all()
    print(k,v.shape,"norm",round(np.linalg.norm(v),4),"maxabs",round(np.abs(v).max(),4))
print("attention correction norm",np.linalg.norm(attn_shift))
np.savez("/work/answer.npz",**out)
np.savez("/work/compression_maps.npz",**maps)
