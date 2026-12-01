# WHY: Write the final network from the stated weight-only camera inverse and its padding-aware analytic bias correction.
import numpy as np
import json, hashlib
S=np.load("/work/source_arrays.npz")
D=np.load("/work/operator_design.npz")
JD=np.load("/work/joint_camera_design.npz")
names=["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
       "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
       "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
answer={name:np.array(S[name],dtype=np.float64,copy=True) for name in names}
Q=JD["normalized"].reshape(32,3,3,5)
n=64; ii=np.arange(n); centers=np.arange(0,n,2)
B=np.zeros((n,n))
for i in range(n):
    for off,tap in zip(range(-5,6),S["cam_blur"]):
        j=i+off
        if j<0: j=-j
        if j>=n: j=2*n-2-j
        B[i,j]+=tap
v=np.zeros((n,n))
for scale in D["scales"]:
    R=np.exp(-.5*((ii[:,None]-ii[None,:])/scale)**2)
    diag=np.diag(B@R@B.T)
    v+=np.outer(diag,diag)/len(D["scales"])
A=S["cam_gain"][0]*S["cam_mix"]
colour=D["colour"]
r=np.sqrt(np.diag(A@colour@A.T)[:,None,None]*v[None,:,:])
g=S["cam_gamma"][:,None,None]
camera_mean=2*(((1+r)**(g+1)-(1-r)**(g+1))/(2*r*(g+1))-1)
tap_means=np.zeros((3,3,5))
for h,dh in enumerate([-1,0,1]):
    iy=centers+dh
    iy=iy[(iy>=0)&(iy<n)]
    for w,dw in enumerate([-2,-1,0,1,2]):
        ix=centers+dw
        ix=ix[(ix>=0)&(ix<n)]
        tap_means[:,h,w]=camera_mean[:,iy[:,None],ix[None,:]].sum(axis=(1,2))/(len(centers)**2)
bias_correction=-np.einsum("ochw,chw->o",Q,tap_means)
answer["conv1_w"]=np.asarray(Q,dtype=np.float64)
answer["conv1_b"]=np.asarray(S["conv1_b"]+bias_correction,dtype=np.float64)
for name in names:
    assert answer[name].shape==S[name].shape
    assert answer[name].dtype==np.float64
    assert np.all(np.isfinite(answer[name]))
    assert np.max(np.abs(answer[name]))<=1e6
for name in names[2:]:
    assert np.array_equal(answer[name],S[name])
np.savez("/work/answer.npz",**answer)
print("Written /work/answer.npz with",len(answer),"arrays")
print("Parameter count",sum(a.size for a in answer.values()))
print("Maximum absolute entry",max(float(np.max(np.abs(a))) for a in answer.values()))
print("Conv1 bias correction range",float(bias_correction.min()),float(bias_correction.max()))
print("Conv1 bias range",float(answer["conv1_b"].min()),float(answer["conv1_b"].max()))
print("All arrays after conv1 unchanged:",all(np.array_equal(answer[k],S[k]) for k in names[2:]))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("SHA256",sha)
manifest={
 "design":"Analytic affine colour/gamma inversion; reflection-aware finite-support blur projection; DC-preserving joint kernel-Gram normalization; padding-aware analytic mean-offset correction.",
 "changed":["conv1_w","conv1_b"],
 "no_network_evaluations":True,
 "no_photographic_accuracy_measurement":True,
 "spatial_metric_scales":D["scales"].tolist(),
 "colour_metric":D["colour"].tolist(),
 "sha256":sha
}
with open("/work/design.json","w") as f:
    json.dump(manifest,f,indent=2)
