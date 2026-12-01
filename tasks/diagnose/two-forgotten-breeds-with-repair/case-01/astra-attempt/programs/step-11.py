# WHY: Construct head-only analytic repair candidates from a normalization-anchor reconstruction of conv5.
import numpy as np
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; B=Z["conv6_w"][:,:,:,0]
H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]
mask=np.zeros(12,dtype=np.float64); mask[pair]=1
p=np.array([.625,.75,.875,1,.875,.75,.625])
mu=-1/S["fit5"][1]
beta=np.median([-S[f"fit{l}"][0]/S[f"fit{l}"][1] for l in [2,3,4,6]])
v=S["S5"].sum(1)
error=v-(beta-Z["conv5_b"])/mu
dm=error/(96*p.sum())
d5=mu*error
print("normalization-anchor mu/beta",mu,beta)
print("inferred conv5 offset parameter: mean/std",d5.mean(),d5.std())
shift=(F-F[keep].mean(0))@H@S["S6"]@d5/8
print("linear equal-gate logit offset contraction",shift)
A0=A-dm[:,None,None]
K=np.einsum("ho,oct,cis->htsi",H,B,A,optimize=True).reshape(128,-1)
K0=np.einsum("ho,oct,cis->htsi",H,B,A0,optimize=True).reshape(128,-1)
G=K@K.T; scale=np.trace(G)/128
bias_coefficient=.5*Z["fc1_b"]+.25*H@Z["conv6_b"]+.125*H@S["S6"]@Z["conv5_b"]
Frel=F-F[keep].mean(0)
for ridge in [.001,.003,.01,.03,.1,.3,1]:
    delta=(Frel@(K0-K))@K.T@np.linalg.inv(G+ridge*scale*np.eye(128))
    newF=F.copy(); newb=fb.copy()
    newF[pair]+=delta[pair]
    newb[pair]-=delta[pair]@bias_coefficient
    fn=f"/work/transport_{ridge:g}.npz"
    np.savez(fn,mask=mask,fc2_w=newF.astype(np.float64),fc2_b=newb.astype(np.float64))
    print("ridge",ridge,"relative edit norms",
          np.linalg.norm(delta[pair],axis=1)/np.linalg.norm(F[pair],axis=1),
          "bias changes",newb[pair]-fb[pair],
          "relative tensor residual",
          np.linalg.norm((newF-F)@K-Frel@(K0-K),axis=1)[pair]/
          np.linalg.norm(Frel@(K0-K),axis=1)[pair])
# A direct bias-offset candidate is also defined entirely from the weight contraction.
nf=F.copy(); nb=fb.copy(); nb[pair]-=shift[pair]
np.savez("/work/offset_only.npz",mask=mask,fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
np.savez("/work/repair_design.npz",mu=np.array(mu),beta=np.array(beta),dm=dm,d5=d5,
         bias_coefficient=bias_coefficient,shift=shift,K=K,K0=K0)
