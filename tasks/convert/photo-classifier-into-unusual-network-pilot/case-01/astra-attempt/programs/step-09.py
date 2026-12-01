# WHY: Update only the weight-factorization component, recompute conservative transport bounds,
# and verify the resulting weight algebra without evaluating any network.
import numpy as np
S=np.load("/work/source_weights.npz")
old=np.load("/work/answer.npz")
Q=np.load("/work/conversion_analysis.npz")
T={k:old[k].copy() for k in old.files}
Mhat=np.load("/work/factor_DC_and_moment.npy")
P=np.load("/work/pool1_kernel.npy")
M=P.transpose(0,2,1,3).reshape(32,12)
B=S["w2"]; d=S["head"][:,1]-S["head"][:,0]
a1=Q["a1"];a2=Q["a2"]
c0=np.pi/4-0.5; beta=-np.pi/12; kappa=1.5
u,s,v=np.linalg.svd(Mhat,full_matrices=False)
H=v[:8]*np.sqrt(s[:8,None])
V=u[:,:8]*np.sqrt(s[:8])
horizontal_scale=0.25/np.sum(abs(H),axis=1)
T["w1"][:]=0;T["w2"][:]=0
for m in range(8):
    T["w1"][m,:,0,3:7]=H[m].reshape(3,4)*horizontal_scale[m]
V=V.reshape(8,4,8).transpose(0,2,1)
for i in range(8):
    for m in range(8):
        T["w2"][i,m,3:7,0]=-a1[i]*V[i,m]/horizontal_scale[m]
Khat=Mhat.reshape(8,4,3,4).transpose(0,2,1,3)
Z1=np.sum(abs(Khat),axis=(1,2,3))+abs(S["b1"])
U1=Z1/2+(1+c0)/(2*a1)
sin_scale=1e-4/max(U1)
T["w4"][:]=0
for i in range(8):
    T["w4"][i,7-i,0,0]=sin_scale
Z2=np.einsum("oiyx,i->o",abs(B),U1)+abs(S["b2"])
transport_scale=0.25/Z2
for o in range(12):
    T["w5a"][o,:8]=B[o]*(transport_scale[o]/sin_scale)
T["b5a"][:]=S["b2"]*transport_scale
for i in range(12):
    T["w8"][i,i,:,:]=a2[i]/(4*transport_scale[i])

R=np.load("/work/mean_recovery.npz")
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
T["w10"][:12,1]=d/(2*eps)
T["w10"][12:,0]=-1/(2*eps)
T["w10"][12:,1]=1/(2*eps)
score_bias=float(S["bias"][1]-S["bias"][0])+np.dot(d,c0/(kappa*a2))-15*anchor_amplitude/4
T["b10"][:]=[-score_bias/2,score_bias/2]
np.savez("/work/answer.npz",**T)

# Effective first linear kernel; this is multiplication of weight tensors, not a forward pass.
effective=-np.einsum("omh,mct->octh",T["w2"][:,:,3:7,0],T["w1"][:,:,0,3:7])
effective=effective.transpose(0,1,3,2)/a1[:,None,None,None]
print("factor-composition error",np.max(abs(effective-Khat)))
print("pooled-filter relative error",np.linalg.norm(Khat-P)/np.linalg.norm(P))
print("conv2 coefficient reconstruction error",max(np.max(abs(T["w5a"][o,:8]*sin_scale/transport_scale[o]-B[o])) for o in range(12)))
print("first tri maximum input excursion",np.max(np.sum(abs(T["w1"]),(1,2,3))))
print("two-tri maximum input excursion",max(transport_scale*Z2))
print("sine maximum input bound",sin_scale*max(U1))
print("auxiliary anchor safety margin",anchor_amplitude-2*auxbound)
print("softsign maximum input bound",eps*(anchor_amplitude+auxbound+max(vbound)))

A={k:Q[k].copy() for k in Q.files}
A.update(Mhat=Mhat,Z1=Z1,U1=U1,Z2=Z2,eps=eps,
         anchor_amplitude=anchor_amplitude,gbound=gbound,
         sin_scale=sin_scale,transport_scale=transport_scale,
         horizontal_scale=horizontal_scale,score_bias=score_bias)
np.savez("/work/conversion_analysis.npz",**A)
print("Final file written, with no network evaluations used in its construction.")
