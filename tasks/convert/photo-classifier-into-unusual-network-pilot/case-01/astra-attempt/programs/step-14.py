# WHY: Install the pool-fused, center-aligned design selected by its weight-operator error.
# Recompute bounds and mean-restoration constants; no EXECUTE outputs are read.
import numpy as np
import shutil
S=np.load("/work/source_weights.npz")
old=np.load("/work/answer.npz")
Q=np.load("/work/conversion_analysis.npz")
F=np.load("/work/pool_fusion.npz")
R=np.load("/work/mean_recovery.npz")
T={k:old[k].copy() for k in old.files}
shutil.copyfile("/work/answer.npz","/work/pre_fusion_candidate.npz")
B=S["w2"];d=S["head"][:,1]-S["head"][:,0]
a1=Q["a1"];a2=Q["a2"]
c0=np.pi/4-.5;beta=-np.pi/12;kappa=1.5
Mhat=F["Mhat"];Khat=F["P4hat"]

u,s,v=np.linalg.svd(Mhat,full_matrices=False)
H=v[:8]*np.sqrt(s[:8,None])
V=u[:,:8]*np.sqrt(s[:8])
hs=.25/np.sum(abs(H),axis=1)
V=V.reshape(8,6,8).transpose(0,2,1)
T["w1"][:]=0;T["w2"][:]=0
for m in range(8):
    T["w1"][m,:,0,:6]=H[m].reshape(3,6)*hs[m]
for i in range(8):
    for m in range(8):
        T["w2"][i,m,:6,0]=-a1[i]*V[i,m]/hs[m]
# Six-tap support is [-3,2]; the last stride selects (1,1), giving
# uniformly centered 4x4 samples with the fused source receptive field.
Z1=np.sum(abs(Khat),axis=(1,2,3))+abs(S["b1"])
U1=Z1/2+(1+c0)/(2*a1)
sin_scale=1e-4/max(U1)
T["w4"][:]=0
for i in range(8):
    T["w4"][i,7-i,0,0]=sin_scale
Z2=np.einsum("oiyx,i->o",abs(B),U1)+abs(S["b2"])
transport_scale=.25/Z2
for o in range(12):
    T["w5a"][o,:8]=B[o]*(transport_scale[o]/sin_scale)
T["b5a"][:]=S["b2"]*transport_scale
T["w8"][:]=0
for i in range(12):
    T["w8"][i,i,1,1]=a2[i]/transport_scale[i]

vbound=Z2/kappa+(abs(beta)+1)/(kappa*a2)
gbound=np.dot(abs(d),vbound)
auxbound=np.sum(abs(R["kernels"][0]))*gbound
anchor_amplitude=2*auxbound+1
eps=1e-12/(1+anchor_amplitude+auxbound+max(vbound))
T["w9"][:]=0
for i in range(12):
    T["w9"][i,i,1,1]=eps/(kappa*a2[i])
for j in range(4):
    for i in range(12):
        T["w9"][12+j,i]=eps*R["kernels"][j]*d[i]/(kappa*a2[i])
    T["w9"][12+j,12]=eps*anchor_amplitude*R["masks"][j]/np.pi
T["w10"][:12,0]=-d/(2*eps)
T["w10"][:12,1]= d/(2*eps)
T["w10"][12:,0]=-1/(2*eps)
T["w10"][12:,1]= 1/(2*eps)
score_bias=float(S["bias"][1]-S["bias"][0])+np.dot(d,c0/(kappa*a2))-15*anchor_amplitude/4
T["b10"][:]=[-score_bias/2,score_bias/2]

np.savez("/work/answer.npz",**T)
A={k:Q[k].copy() for k in Q.files}
A.update(Mhat=Mhat,Z1=Z1,U1=U1,Z2=Z2,eps=eps,
         anchor_amplitude=anchor_amplitude,gbound=gbound,
         sin_scale=sin_scale,transport_scale=transport_scale,
         horizontal_scale=hs,score_bias=score_bias,pool_width=np.array(4))
np.savez("/work/conversion_analysis.npz",**A)
effective=-np.einsum("omh,mct->och t",
                    T["w2"][:,:,:6,0],T["w1"][:,:,0,:6])/a1[:,None,None,None]
print("first kernel composition error",np.max(abs(effective-Khat)))
print("transport bound",max(transport_scale*Z2))
print("anchor safety margin",anchor_amplitude-2*auxbound)
print("constant offset",score_bias)
print("finite float64 tensors",all(t.dtype==np.float64 and np.isfinite(t).all() for t in T.values()))
