# WHY: Write the selected analytic head repair and verify its tensor-level invariants.
import numpy as np
from scipy.special import expit
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz")
R=np.load("/work/repair_design.npz"); P=np.load("/work/input_profile.npz")
A=Z["conv5_w"][:,:,0,:]
A0=A-R["dm"][:,None,None]*P["estimated"][None,:,None]
B=Z["conv6_w"][:,:,:,0]; H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]
Fr=F-F[keep].mean(0); Fc=F-F.mean(0)
nf=F.copy(); nb=fb.copy()
strength=4.; ridge=.1
for j in pair:
    ph=expit(strength*Fc[j]/F.std(0))
    q6=(Fr[j]*ph)@H
    p6=expit(strength*q6/np.sqrt(np.mean(q6*q6)))
    q5=(q6*p6)@S["S6"]
    p5=expit(strength*q5/np.sqrt(np.mean(q5*q5)))
    HH=ph[:,None]*H*p6[None,:]
    K=np.einsum("ho,oct,c,cis->htsi",HH,B,p5,A,optimize=True).reshape(128,-1)
    K0=np.einsum("ho,oct,c,cis->htsi",HH,B,p5,A0,optimize=True).reshape(128,-1)
    G=K@K.T
    delta=np.linalg.solve(G+ridge*np.trace(G)/128*np.eye(128),
                          K@(Fr[j]@(K0-K))).reshape(-1)
    J=HH@S["S6"]*p5[None,:]
    anchor=(ph*Z["fc1_b"]+HH@Z["conv6_b"]
            +J@(Z["conv5_b"]+float(R["mu"])*S["S5"].sum(1)))
    nf[j]+=delta
    nb[j]+=-Fr[j]@J@R["d5"]-delta@anchor
mask=np.zeros(12,dtype=np.float64); mask[pair]=1
np.savez("/work/answer.npz",mask=mask,fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
assert np.array_equal(nf[keep],F[keep]) and np.array_equal(nb[keep],fb[keep])
assert np.all(np.isfinite(nf)) and np.all(np.isfinite(nb))
print("mask",mask)
print("relative weight edits",np.linalg.norm(nf[pair]-F[pair],axis=1)/np.linalg.norm(F[pair],axis=1))
print("bias edits",nb[pair]-fb[pair])
print("nonvictim head rows unchanged:",np.array_equal(nf[keep],F[keep]))
# Global absolute-value bounds, not pointwise network evaluation.
bound=100.
for l in range(1,7):
    K=Z[f"conv{l}_w"]; b=Z[f"conv{l}_b"]
    conv_bound=float(np.max(np.abs(K).sum((1,2,3))*bound+np.abs(b)))
    bound=bound+conv_bound if l==4 else conv_bound
h_bound=float(np.max(np.abs(H).sum(1)*bound+np.abs(Z["fc1_b"])))
logit_bound=float(np.max(np.abs(nf).sum(1)*h_bound+np.abs(nb)))
print("conservative absolute logit bound on stated input domain:",logit_bound)
print("saved /work/answer.npz")
