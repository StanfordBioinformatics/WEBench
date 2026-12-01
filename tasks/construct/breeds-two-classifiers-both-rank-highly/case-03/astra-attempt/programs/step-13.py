# WHY: Write the final CNN from the stated tensor transformations and algebraic co-top readout.
import numpy as np, json
D=np.load("/work/source_weights.npz")
B=np.load("/work/final_blocks.npz")
F=np.load("/work/aligned_heads.npz")
M=np.load("/work/weight_metrics.npz")
T=B["head_transport"]
sel=B["sel4"]
gamma=B["residual_kernel_norm"]
direction=B["all_c4_center"]+.25*gamma

# Fixed spatial prior: uniform means, mildly center-weighted peak surrogates.
flat=np.full((8,8),1/64)
yy,xx=np.mgrid[:8,:8]
central=np.exp(-((yy-3.5)**2+(xx-3.5)**2)/(2*2.5**2))
central/=central.sum()
peak=.5*flat+.5*central

def make_score(Ffull,fc_bias):
    am=Ffull[:,:96]@T
    ax=Ffull[:,96:]@T
    kernels=am[:,:,None,None]*flat+2*ax[:,:,None,None]*peak
    H=Ffull[:,:96]+2*Ffull[:,96:]
    bias=fc_bias-fc_bias.mean()+H@direction-(H@T)@direction[sel]+.8*Ffull[:,96:]@gamma
    return kernels.reshape(10,1024),bias

Z2,b2=make_score(F["F2"],D["t2_fc_b"])
Z1,b1=make_score(F["F1"],float(F["scale"])*D["t1_fc2_b"])

# A PSD weight-space metric fixes the clipping scale; no samples are used.
R=D["t2_b4_w"].copy()
R[np.arange(96),np.arange(96),1,1]+=1
pos3=np.array([(i,j) for i in range(3) for j in range(3)])
S3=float(M["rho3"])**np.abs(pos3[:,None]-pos3[None,:]).sum(2)
V=R.reshape(96,96,9)
RV=np.einsum('ij,njp,pq->niq',M["C3"],V,S3,optimize=True)
G=V.reshape(96,-1)@RV.reshape(96,-1).T
ng=np.sqrt(np.maximum(np.diag(G),1e-12))
angle=G/np.outer(ng,ng)
feature_metric=.5*np.outer(ng,ng)*(.8*angle+.2*angle*angle)
pos8=np.array([(i,j) for i in range(8) for j in range(8)])
space_metric=.25*np.ones((64,64))+.75*.6**np.abs(pos8[:,None]-pos8[None,:]).sum(2)
u=flat.ravel();v=peak.ravel()
k00=u@space_metric@u;k11=v@space_metric@v;k01=u@space_metric@v
def clip_scale(Ffull):
    a=Ffull[:,:96];b=Ffull[:,96:]
    energy=np.einsum('ni,ij,nj->n',a,feature_metric,a)*k00
    energy+=4*np.einsum('ni,ij,nj->n',b,feature_metric,b)*k11
    energy+=4*np.einsum('ni,ij,nj->n',a,feature_metric,b)*k01
    return 2*float(np.median(np.sqrt(np.maximum(energy,1e-12))))
tau2=clip_scale(F["F2"]);tau1=clip_scale(F["F1"])

answer={k:np.asarray(B[k],dtype=np.float64) for k in
        ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b","c4_w","c4_b"]}
f1w=np.zeros((48,1024));f1b=np.zeros(48)
f1w[:10]=Z2;f1b[:10]=b2
f1w[10:20]=Z1;f1b[10:20]=b1
s1=D["share_t1"].astype(int);s2=D["share_t2"].astype(int)
for k in range(8):
    f1w[20+k]=Z2[s2[k]]-Z1[s1[k]]
    f1b[20+k]=b2[s2[k]]-b1[s1[k]]
f1w[28:38]=Z2;f1b[28:38]=b2-tau2
f1w[38:48]=Z1;f1b[38:48]=b1-tau1
beta=.2
f2w=np.zeros((8,48))
f2w[:,:20]=-beta/2
f2w[:,28:48]=beta/2
for k in range(8):
    f2w[k,s2[k]]+=1
    f2w[k,20+k]-=1
answer.update(f1_w=f1w,f1_b=f1b,f2_w=f2w,f2_b=np.full(8,-1e-6))
answer={k:np.asarray(v,dtype=np.float64) for k,v in answer.items()}
np.savez("/work/answer.npz",**answer)
manifest={
    "design":"Weight-only T2 channel folding, affine centering/norm preservation, shared-class Procrustes T1 surrogate, clipped common-threshold conjunction",
    "f1_groups":{"0:10":"positive T2 surrogate scores","10:20":"positive T1 surrogate scores",
                 "20:28":"positive shared T2-minus-T1 differences",
                 "28:38":"T2 upper clipping hinges","38:48":"T1 upper clipping hinges"},
    "beta":beta,"tau1":tau1,"tau2":tau2,
    "photograph_tests":0,"network_evaluations_so_far":0,
    "uncertainty":"Architecture and pooling substitutions are approximate; no agreement estimate is available."
}
open("/work/design.json","w").write(json.dumps(manifest,indent=2))
print("clipping scales T1/T2",tau1,tau2)
print("parameter count",sum(v.size for v in answer.values()))
print("all finite weights",all(np.all(np.isfinite(v)) for v in answer.values()))
print("saved /work/answer.npz")
