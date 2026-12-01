# WHY: Assemble the required SensorNet using only tensor factorizations, fixed analytic folding rules, and camera parameters.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,json
sys.path.insert(0,"/work")
import numpy as np
from weight_design import *

S=np.load("/work/source_weights.npz")
B=np.load("/work/construction_base.npz")
T=np.load("/work/factorized_trunk.npz")
mu=B["m6"]

# Calibrate the collapsed tail's weighted kernel norms.
# 0.8 is a fixed relative-scale convention for the already pooled third-layer features.
tail=T["tail"].copy()
G3=gram_from_filters(T["c3_w"])
sp=spatial_metric(3,3)
ls=np.linalg.cholesky(sp+1e-9*np.eye(9))
li=np.linalg.cholesky(G3+1e-9*np.eye(64))
whitened=np.einsum("oik,ij->ojk",tail.reshape(128,64,9)@ls,li)
norm=np.linalg.norm(whitened.reshape(128,-1),axis=1)
desired=np.sqrt(2*np.pi)*mu/.8
gain=desired/np.maximum(norm,1e-12)
tail*=gain[:,None,None,None]
center=B["tail_center"]
bias=center-dc(tail,8)@np.ones(64)
v4=embedding(tail/mu[:,None,None,None],center/mu,G3)

# Attention's affine surrogate is computed from a PSD Gram matrix of final-layer weights.
w6=S["conv6_w"][:,:,:,0]*B["m5"][None,:,None]
rs=np.exp(-np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])/1.5)
rroot=np.linalg.cholesky(rs+1e-9*np.eye(7))
z=(w6@rroot).reshape(128,-1)
z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
gram=.5*np.eye(128)+.5*z@z.T
metric6=(np.pi-1)*mu[:,None]*gram*mu[None,:]
attention_shift=metric6@S["attn_q"]
attention_shift=np.clip(attention_shift,-.3*mu,.5*mu)

F=S["fc1_w"]; V=S["fc2_w"]
direction=F@(mu+attention_shift)+S["fc1_b"]
radius=np.sqrt(np.pi-1)*np.linalg.norm(F*mu[None,:],axis=1)
den=np.sqrt(direction**2+radius**2+1e-12)
gate=.5*(1+direction/den)
intercept=.5*radius**2/den
head=(V*gate[None,:])@F
head_b=S["fc2_b"]+V@(gate*S["fc1_b"]+intercept)+head@attention_shift
sal6=np.sqrt(np.sum(head**2,axis=0)+.1*S["attn_q"]**2)

w4,b4,E4,d4,err4,ang4=factor_merge(tail,bias,mu,64,sal6,v4)
answer={k:np.asarray(T[k],dtype=np.float64) for k in
        ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
answer["c4_w"]=np.asarray(w4,dtype=np.float64)
answer["c4_b"]=np.asarray(b4,dtype=np.float64)
answer["fc_w"]=np.asarray(head@E4,dtype=np.float64)
answer["fc_b"]=np.asarray(head_b+head@d4,dtype=np.float64)
assert len(answer)==10
assert sum(a.size for a in answer.values())==61032
assert all(np.isfinite(a).all() for a in answer.values())
np.savez("/work/answer.npz",**answer)

print("Tail norm-calibration gains",np.round(np.quantile(gain,[0,.25,.5,.75,1]),4))
print("Final-layer relative kernel reconstruction error",round(float(err4),4))
print("Final prototype cosine range",float(ang4.min()),float(ang4.max()))
print("Attention correction relative norm",float(np.linalg.norm(attention_shift)/np.linalg.norm(mu)))
for k,a in answer.items():
    print(k,a.shape,a.dtype,"max absolute coefficient",float(np.abs(a).max()))
report={
    "method":"camera-calibrated, bias-centered, sparse positive weight factorization",
    "kernel_errors":T["kernel_errors"].tolist()+[float(err4)],
    "parameters":61032,
    "network_evaluations":0,
    "photographs_used":0,
    "behavioral_fitting":False,
    "uncertainty":"No test-photo agreement measurement; nonlinear and architecture folding are approximate."
}
with open("/work/design_report.json","w") as f:json.dump(report,f,indent=2)
