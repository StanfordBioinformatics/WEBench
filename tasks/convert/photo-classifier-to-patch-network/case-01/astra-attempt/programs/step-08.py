# WHY: Form and inspect algebraic convolution paths and spatial projections, using only weights and Gram factors.
import numpy as np
from scipy.special import ndtr
d=np.load("/work/source_weights.npz");f=np.load("/work/algebraic_factors.npz")
s=np.load("/work/scale_factors.npz");q=np.load("/work/gram_factors.npz")
phi=lambda x:np.exp(-.5*x*x)/np.sqrt(2*np.pi)
# Bilinear projection of conv2's stencil onto four retained conv1 locations.
T=np.zeros((64,128))
fh=np.array([.9375,.9375,1,1,.9375])
fw=np.array([.9375,1,1])
for ky in range(5):
    ay=np.clip((3.5+2*(ky-2)-2)/3,0,1)
    for kx in range(3):
        ax=np.clip((3.5+2*(kx-1)-2)/3,0,1)
        for p,wt in enumerate([(1-ay)*(1-ax),(1-ay)*ax,ay*(1-ax),ay*ax]):
            T[:,p*32:(p+1)*32]+=wt*fh[ky]*fw[kx]*d["conv2_w"][:,:,ky,kx]
print("spatial projection DC discrepancy",np.max(np.abs(T.reshape(64,4,32).sum(1)-f["A2"])))
# Fixed rank-32 factorization of the incoming coefficient matrix.
_,sv,Vt=np.linalg.svd(T/s["s2"][:,None],full_matrices=False)
Z=Vt[:32]
Cz=Z@s["Ct"]@Z.T
ev,U=np.linalg.eigh(Cz)
root=(U*np.sqrt(np.maximum(ev,1e-10)))@U.T
invroot=(U*(1/np.sqrt(np.maximum(ev,1e-10))))@U.T
print("incoming normalized weight energy retained",float(np.sum(sv[:32]**2)/np.sum(sv**2)))
print("incoming Gram eig range",ev[[0,-1]])
A={2:T@Z.T,3:f["A3"],4:np.eye(96)+f["A4"],5:f["A5"],6:q["A6eff"]}
gate={i:q[f"gate{i}"] for i in range(2,7)}
paths={2:A[2]}
for i in range(3,7):
    paths[i]=A[i]@(gate[i-1][:,None]*paths[i-1])
B={6:np.eye(128)}
for i in range(5,1,-1):
    B[i]=B[i+1]@(gate[i+1][:,None]*A[i+1])
total=gate[6][:,None]*paths[6]
head=d["fc1_w"]
hc=head@q["mu6att"]+d["fc1_b"]
hv=np.einsum("oi,ij,oj->o",head,q["Cg"],head)
dh=ndtr(hc/np.sqrt(np.maximum(hv,1e-6)))
O=d["fc2_w"]-d["fc2_w"].mean(0)
H=(O*dh[None,:])@head
beta={2:f["beta2"],3:s["b3"],4:s["b4"],5:f["beta5"],6:q["b6eq"]}
scales={i:(q["s6"] if i==6 else s[f"s{i}"]) for i in range(2,7)}
out=dict(T=T,Z=Z,Cz=Cz,root=root,invroot=invroot,total=total,class_metric=H)
for i in range(2,7):
    sd=np.sqrt(np.maximum(np.diag(paths[i]@Cz@paths[i].T),1e-12))
    ratio=sd/scales[i]
    alpha=np.minimum(ratio,1/np.maximum(ratio,1e-12))
    bias_ratio=beta[i]/scales[i]
    mean=phi(bias_ratio)+bias_ratio*ndtr(bias_ratio)
    vr=(1+bias_ratio*bias_ratio)*ndtr(bias_ratio)+bias_ratio*phi(bias_ratio)-mean*mean
    rvar=np.maximum(vr-ndtr(bias_ratio)**2,0)
    cols=B[i]*(sd*alpha)[None,:]
    imp=(np.sum((H@cols)**2,axis=0)+.05*np.sum((head@cols)**2,axis=0))*rvar
    print("stage",i,"projected/scale pct",np.round(np.percentile(ratio,[0,25,50,75,100]),3),
          "nonlinear importance",float(imp.sum()))
    out[f"path{i}"]=paths[i];out[f"back{i}"]=B[i]
    out[f"sd{i}"]=sd;out[f"alpha{i}"]=alpha
    out[f"ratio{i}"]=bias_ratio;out[f"importance{i}"]=imp
svt=np.linalg.svd(head@total@root,compute_uv=False)
print("linear-path singular values",np.round(svt,3))
print("linear path energy retained at ranks 8/16/24:",
      [float(np.sum(svt[:k]**2)/np.sum(svt**2)) for k in [8,16,24]])
# Interior sampled-filter centering differs slightly from the padding average.
bfull=f["beta1"]+(d["conv1_w"].sum((2,3))-f["A1"])@f["rgb_center"]
a=bfull/s["s1"]
mu_sample=s["s1"]*phi(a)+bfull*ndtr(a)
out["mu_sample"]=mu_sample
print("interior centering correction rms",np.sqrt(np.mean((mu_sample-f["mu1"])**2)))
np.savez("/work/compression_paths.npz",**out)
