# WHY: Construct the submission solely from folded weights, analytic BN-based coefficients,
# and a pooling-aware weighted rank-12 factorisation.
import numpy as np
from scipy.special import ndtr
S=np.load("/work/source_weights.npz")
D=np.load("/work/folded.npz")
J=np.load("/work/weight_geometry.npz")
C,b,F,f=[D[k].astype(np.float64) for k in ("C","b","F","f")]
beta=S["bn6_beta"].astype(np.float64)
# Stored BN parameters define fixed scalar affine coefficients:
# relu(y) is replaced by p*(y-beta)+mu.
sd=np.abs(S["bn6_gamma"].astype(np.float64))
p=ndtr(beta/sd)
q=sd*np.exp(-0.5*(beta/sd)**2)/np.sqrt(2*np.pi)
mu=p*beta+q
K=F*p[None,:]
T=J["T"].astype(np.float64)
H=S["fc2_w"].astype(np.float64)
G=H.T@H+np.diag(np.sum(H*H,axis=0))
eig,V=np.linalg.eigh(G)
Gh=(V*np.sqrt(eig)[None,:])@V.T
Gih=(V*(1/np.sqrt(eig))[None,:])@V.T
Cp=np.einsum("ick,kr->icr",C.reshape(128,128,7),T).reshape(128,-1)
A=Gh@K@Cp
U,sv,Vt=np.linalg.svd(A,full_matrices=False)
U=U[:,:12]
# O@R is the chosen rank-12 projection of K in the downstream weight metric.
O=Gih@U
R=U.T@Gh@K
B=R@C
bc=R@(b-beta)
row_scale=np.linalg.norm(B,axis=1)
B=B/row_scale[:,None]
bc=bc/row_scale
O=O*row_scale[None,:]
# Select equivalent basis signs by a weight-only numerical conditioning criterion.
signs=1-2*((np.arange(4096)[:,None]>>np.arange(12))&1)
scores=np.max(np.abs(O@signs.T),axis=0)
sg=signs[np.argmin(scores)].astype(float)
B*=sg[:,None]; bc*=sg; O*=sg[None,:]
# Positive translation keeps the compressed rectifiers in their affine regime.
# The translation is cancelled algebraically in fc1.
translation=np.full(12,64.0,dtype=np.float64)
cw=B.reshape(12,128,7,1)
cb=bc+translation
fw=O
fb=f+F@mu-O@translation
answer=dict(conv6_w=cw,conv6_b=cb,fc1_w=fw,fc1_b=fb)
for name,a in answer.items():
    a=np.ascontiguousarray(a,dtype=np.float64)
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    answer[name]=a
    print(name,a.shape,a.dtype,"maximum magnitude",np.max(np.abs(a)))
np.savez("/work/answer.npz",**answer)
# Weight-only reconstruction diagnostics, not network evaluations.
approx=O@np.einsum("jck,kr->jcr",B.reshape(12,128,7),T).reshape(12,-1)
err=np.linalg.norm(Gh@(K@Cp-approx))**2/np.linalg.norm(A)**2
print("weighted pooled squared coefficient error",err)
print("unweighted pooled squared coefficient error",
      np.linalg.norm(K@Cp-approx)**2/np.linalg.norm(K@Cp)**2)
print("centred reference algebra error",
      np.max(np.abs(O@translation+fb-(f+F@mu))))
np.savez("/work/design_diagnostics.npz",singular_values=sv,
         weighted_squared_error=np.array(err),p=p,mu=mu)
with open("/work/design.txt","w") as out:
    out.write("BN-folded, analytically affine-linearized layer 6; centred using BN6 beta.\n"
              "Rank 12 selected from pooling-aware weight operator in metric "
              "fc2_w.T@fc2_w + diag(column squared norms).\n"
              "Unit-row incoming factors shifted by 64; shifts cancelled by fc1 bias.\n"
              "No examples, network outputs, or activations used to construct weights.\n"
              "The positive shift is not a certified bound over every allowed input.\n")
